# Copyright 2026 The Newton Developers
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Time a fixed rollout in a fresh process so the CUDA pool peak covers one case."""

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import mujoco
import numpy as np
import warp as wp

import mujoco_warp as mjw

# XML path, contacts per world, rows per world, steps in each timed rollout.
SCENES = {
  "humanoid": ("humanoid/humanoid.xml", 24, 64, 8),
  "trio": ("humanoid/three_humanoids.xml", 100, 192, 8),
  "trio_force": ("humanoid/three_humanoids.xml", 100, 192, 8),
  "g1": ("unitree_g1_flat/scene_flat.xml", 48, 192, 4),
  "g1_terrain": ("unitree_g1_hfield/scene_hfield.xml", 48, 192, 4),
  "hand": ("sharpa_wave/scene.xml", 48, 160, 8),
}
STATE = ("qpos", "qvel", "qacc_warmstart", "ctrl", "xfrc_applied")
CHECK = (
  "qpos",
  "qvel",
  "qacc",
  "qacc_smooth",
  "qfrc_constraint",
  "qfrc_actuator",
  "sensordata",
  "nacon",
  "nefc",
  "solver_niter",
)


def scene(args):
  path, contacts, rows, steps = SCENES[args.scene]
  steps = args.steps or steps
  external = not path.startswith("humanoid/")
  root = args.assets if external else Path("benchmarks")
  model = mujoco.MjModel.from_xml_path(str(root / path))
  ref = mujoco.MjData(model)
  controls = {}
  if external:
    replay = "grasp_mug.npz" if args.scene == "hand" else "shuffle_dance.npz"
    with np.load((root / path).with_name(replay)) as seq:
      if args.frame >= len(seq["ctrl"]):
        raise ValueError("Starting frame outside the control sequence")
      ref.qpos[:] = seq["qpos"][args.frame]
      ref.qvel[:] = seq["qvel"][args.frame]
      ref.ctrl[:] = seq["ctrl"][args.frame]
      ref.time = seq["times"][args.frame]
      interval = round(float(seq["times"][1] - seq["times"][0]) / model.opt.timestep)
      if interval < 1 or args.frame + (steps - 1) // interval >= len(seq["ctrl"]):
        raise ValueError("Replayed steps exceed available controls")
      for k in range(interval, steps, interval):
        controls[k] = seq["ctrl"][args.frame + k // interval]
  elif model.nkey:
    mujoco.mj_resetDataKeyframe(model, ref, 0)
  mujoco.mj_forward(model, ref)
  m = mjw.put_model(model)
  m.opt.deterministic = args.deterministic
  d = mjw.put_data(model, ref, nworld=args.worlds, nconmax=contacts, njmax=rows)
  if args.scene == "trio_force":
    rng = np.random.default_rng(2203)
    vel = d.qvel.numpy().copy()
    vel += 0.04 * rng.standard_normal(vel.shape)
    d.qvel.assign(vel)
    force = np.zeros((*d.xfrc_applied.shape, 6), dtype=np.float32)
    force[:, 1::6] = 0.01 * rng.standard_normal(force[:, 1::6].shape)
    d.xfrc_applied.assign(force)
  return m, d, controls, steps


def check(d, h):
  flags = d.overflow.numpy()
  if flags.any():
    raise RuntimeError(f"Step overflow flags {np.unique(flags)}")
  for name in CHECK:
    x = getattr(d, name).numpy()
    if not np.all(np.isfinite(x)):
      raise RuntimeError(f"Nonfinite values in {name}")
    h.update(name.encode())
    h.update(x.tobytes())
  return [int(d.nacon.numpy()[0]), int(d.nefc.numpy().max()), int(d.solver_niter.numpy().max())]


def run(args):
  wp.config.log_level = wp.LOG_WARNING
  wp.init()
  wp.set_device("cuda:0")
  if not wp.is_mempool_enabled(wp.get_device()):
    raise RuntimeError("This benchmark needs Warp's CUDA memory pool")
  m, d, controls, steps = scene(args)
  wp.synchronize()
  model_data = wp.get_mempool_used_mem_current()
  ctrl = {k: wp.array(np.tile(c, (d.nworld, 1)), dtype=float) for k, c in controls.items()}
  initial = {name: wp.clone(getattr(d, name)) for name in (*STATE, "time")}

  def reset():
    mjw.reset_data(m, d)
    for name, value in initial.items():
      wp.copy(getattr(d, name), value)
    wp.synchronize()

  # Compile first. The graph captures one step and reuses it for every launch.
  mw_hash = hashlib.sha256()
  for name, arr in initial.items():
    mw_hash.update(name.encode())
    mw_hash.update(arr.numpy().tobytes())
  for value in ctrl.values():
    mw_hash.update(value.numpy().tobytes())
  mjw.step(m, d)
  wp.synchronize()
  reset()
  before = wp.get_mempool_used_mem_current()
  with wp.ScopedCapture() as graph:
    mjw.step(m, d)
  wp.synchronize()
  retained = wp.get_mempool_used_mem_current() - before

  def step(k):
    if k in ctrl:
      wp.copy(d.ctrl, ctrl[k])
    wp.capture_launch(graph.graph)

  def validate():
    reset()
    h = hashlib.sha256()
    stats = []
    for k in range(steps):
      step(k)
      stats.append(check(d, h))
    return h.hexdigest(), stats

  digest, stats = validate()
  if args.deterministic and validate() != (digest, stats):
    raise RuntimeError("Captured deterministic rollout did not replay identically")
  begin, end = wp.Event(enable_timing=True), wp.Event(enable_timing=True)
  gpu, host = [], []
  for _ in range(args.repeats):
    reset()
    t0 = time.perf_counter()
    wp.record_event(begin)
    for k in range(steps):
      step(k)
    wp.record_event(end)
    wp.synchronize_event(end)
    host.append((time.perf_counter() - t0) * 1e6 / steps)
    gpu.append(wp.get_event_elapsed_time(begin, end) * 1e3 / steps)
    if d.overflow.numpy().any() or not np.isfinite(d.qpos.numpy()).all():
      raise RuntimeError("Invalid timed rollout")
  return {
    "scene": args.scene,
    "worlds": args.worlds,
    "deterministic": int(m.opt.deterministic),
    "frame": args.frame,
    "steps": steps,
    "repeats": args.repeats,
    "median_us": statistics.median(gpu),
    "min_us": min(gpu),
    "max_us": max(gpu),
    "wall_us": statistics.median(host),
    "model_data_bytes": model_data,
    "capture_extra_bytes": retained,
    "peak_pool_bytes": wp.get_mempool_used_mem_high(),
    "max_contacts": max(v[0] for v in stats),
    "max_rows": max(v[1] for v in stats),
    "max_iterations": max(v[2] for v in stats),
    "inputs": mw_hash.hexdigest(),
    "outputs": digest,
  }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("scene", choices=SCENES)
  parser.add_argument("worlds", type=int)
  parser.add_argument("output", type=Path)
  parser.add_argument("--deterministic", action="store_true")
  parser.add_argument("--assets", type=Path, default=Path("/tmp/benchmark_assets"))
  parser.add_argument("--frame", type=int, default=0)
  parser.add_argument("--repeats", type=int, default=7)
  parser.add_argument("--steps", type=int, help="Number of simulation steps per rollout")
  args = parser.parse_args()
  if args.steps is not None and args.steps < 1:
    parser.error("Choose at least one step")
  if args.worlds < 1 or args.repeats < 1 or args.frame < 0 or (args.frame and not args.scene.startswith("g1")):
    parser.error("World and repeat counts must be positive. Only G1 has additional starting frames.")
  result = run(args)
  print(json.dumps(result))
  args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
  main()
