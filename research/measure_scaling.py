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

"""Time the current MuJoCo Warp import and save reproducible measurements in JSON."""

import argparse
import gc
import hashlib
import json
import statistics
import tempfile
import time
import tracemalloc
from pathlib import Path
from unittest import mock

import mujoco
import numpy as np
import warp as wp
from scaling_scenes import block_mass
from scaling_scenes import camera
from scaling_scenes import free_bodies
from scaling_scenes import pair_sensors
from scaling_scenes import sensors
from scenes import scene_path

import mujoco_warp as mjw
from mujoco_warp._src import io
from mujoco_warp._src import smooth

# (worlds, contact capacity per world, constraint row capacity per world)
UPLOAD = {
  "humanoid-small": (1, 32, 128),
  "humanoid": (4096, 32, 128),
  "read-trio": (2048, 128, 384),
  "aloha": (1024, 128, 512),
  "mug": (8192, 64, 256),
}
CAMERAS = {"ortho", "persp", "stack", "plane", "boxes", "walls"}
SIMULATIONS = ("steps", "stress")
CASES = {
  "steps": {
    "both": [(16, 1024), (64, 256), (256, 128), (1024, 64), (2048, 32), (4096, 16)],
    "touch": [(1024, 64)],
    "contact": [(1024, 64)],
    "ortho": [(4, 4), (16, 4), (32, 4), (64, 4)],
    "persp": [(4, 4), (16, 4), (32, 4), (64, 4)],
    "stack": [(256, 4)],
    "plane": [(480, 2), (1080, 1)],
  },
  "stress": {
    "stack": [(32, 4), (1024, 4), (4096, 4)],
    "boxes": [(8, 4), (64, 4)],
    "walls": [(4096, 4)],
    "shared": [(4, 64), (128, 16), (128, 128), (384, 16), (384, 128)],
  },
  "setup": {
    **{name: [(1, dims[0])] for name, dims in UPLOAD.items()},
    "free": [(n, 1) for n in (128, 512, 1024, 2048)],
    "pairs": [(n, 1) for n in (1, 16, 64, 160)],
    "blocks": [(n, 1) for n in (1, 128, 512, 1024)],
    "model": [(n, 1) for n in (16, 512, 1024)],
  },
  "overrides": {"overrides": [(n, 1) for n in (256, 513, 720, 1024, 2048, 4096)]},
  "topology": {
    "pile": [(n, 1) for n in (128, 720, 1024, 2048, 4096)],
    "branches": [(n, 1) for n in (4, 128, 384)],
  },
  "large": {"blocks": [(2048, 1), (4096, 1)], "model": [(2048, 1), (4096, 1)]},
}
STATE = ("time", "qpos", "qvel", "qacc", "qfrc_constraint", "qfrc_smooth", "sensordata", "nacon", "nefc", "overflow")


def digest(h, name, array):
  """Include field boundaries and precision, and flag non-finite simulation results."""
  a = array.numpy()
  if not np.isfinite(a).all():
    raise ValueError(f"Non-finite {name}")
  h.update(f"{name} {a.shape} {a.dtype}".encode())
  h.update(a.tobytes())


def snapshot(obj, fields):
  h = hashlib.sha256()
  for field in fields:
    digest(h, field, getattr(obj, field))
  return h.hexdigest()


def timing(samples):
  return {"median_us": statistics.median(samples), "min_us": min(samples), "max_us": max(samples)}


def allocate(fn, verify, repeats):
  """Synchronize around calls, then measure host and live device bytes in a separate call."""
  warmup = fn()
  wp.synchronize()
  del warmup
  samples = []
  for _ in range(repeats):
    gc.collect()
    wp.synchronize()
    t0 = time.perf_counter()
    result = fn()
    wp.synchronize()
    samples.append((time.perf_counter() - t0) * 1e6)
    del result
  gc.collect()
  wp.synchronize()
  cuda = wp.get_device().is_cuda
  before = wp.get_mempool_used_mem_current() if cuda else 0
  tracemalloc.start()
  try:
    result = fn()
    wp.synchronize()
    peak = tracemalloc.get_traced_memory()[1]
  finally:
    tracemalloc.stop()
  live = wp.get_mempool_used_mem_current() - before if cuda else None
  return {**timing(samples), "peak_host_bytes": peak, "live_pool_bytes": live, "check": verify(result)}


def topology(name, n):
  """All pairs eligible, or many branches sharing a deep trunk."""
  if name == "overrides":
    last = n - 1
    first = str(0).zfill(len(str(n)))
    second = str(1).zfill(len(str(n)))
    return mujoco.MjModel.from_xml_string(f"""
      <mujoco>
        <option solver="CG" jacobian="sparse"/>
        <size memory="128M"/>
        <worldbody>
          <replicate count="{n}" offset=".021 0 0"><body><freejoint/><geom name="g" size=".01"/></body></replicate>
        </worldbody>
        <contact><pair geom1="g{first}" geom2="g{second}" condim="6"/></contact>
        <sensor><distance geom1="g{last}" geom2="g{second}" cutoff="1"/></sensor>
      </mujoco>
    """)
  if name == "pile":
    return mujoco.MjModel.from_xml_string(f"""
      <mujoco>
        <option solver="CG" jacobian="sparse"/>
        <size memory="128M"/>
        <worldbody>
          <replicate count="{n}" offset=".021 0 0"><body><freejoint/><geom size=".01"/></body></replicate>
        </worldbody>
      </mujoco>
    """)
  spec = mujoco.MjSpec()
  if name == "shared":
    spec.option.gravity[:] = 0
    spec.option.timestep = 0.0005
    spec.option.solver = mujoco.mjtSolver.mjSOL_CG
    spec.option.jacobian = mujoco.mjtJacobian.mjJAC_SPARSE
  body = spec.worldbody.add_body()
  body.add_freejoint()
  body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.01, 0, 0])
  for _ in range(n - 1):
    body = body.add_body(pos=[0.01, 0, 0])
  for _ in range({4: 4, 128: 1024, 384: 2048}[n]):
    body.add_body(pos=[0.01, 0, 0])
  return spec.compile()


def setup(name, n, worlds, repeats, temp):
  if name in ("pile", "branches", "overrides"):
    model = topology(name, n)

    def check(m):
      if name in ("pile", "overrides"):
        assert sum(m.geom_pair_type_count) == n * (n - 1) // 2
        assert m.max_efc_J_rownnz == 12
      return snapshot(
        m, ("body_branches", "body_branch_start", "nxn_geom_pair_filtered", "nxn_pairid_filtered", "nxn_geom_pair_body")
      )

    yield "put_model", allocate(lambda: mjw.put_model(model), check, repeats)
  elif name in UPLOAD:
    model = mujoco.MjModel.from_xml_path(str(scene_path(name.removesuffix("-small"), temp)))
    _, contacts, rows = UPLOAD[name]
    kw = dict(nworld=worlds, nconmax=contacts, njmax=rows)
    data = mujoco.MjData(model)
    if model.nkey:
      mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    fields = ("time", "qpos", "qvel", "ctrl", "sensordata", "nacon", "nefc")

    def check(obj):
      return snapshot(obj, fields)

    yield "make_data", allocate(lambda: mjw.make_data(model, **kw), check, repeats)
    yield "put_data", allocate(lambda: mjw.put_data(model, data, **kw), check, repeats)
  elif name == "free":
    model = mujoco.MjModel.from_xml_string(free_bodies(n))
    yield "width", allocate(lambda: io._calculate_max_contact_nnz(model), int, repeats)
    yield (
      "make_data",
      allocate(lambda: mjw.make_data(model, nworld=1, nconmax=n, njmax=4 * n), lambda d: int(d.njmax_nnz), repeats),
    )
  elif name == "blocks":
    model = mujoco.MjModel.from_xml_string(block_mass(n))
    data = mujoco.MjData(model)
    data.qpos[7::9] = np.sin(np.arange(n))
    data.qpos[8::9] = np.cos(np.arange(n))
    mujoco.mj_forward(model, data)
    yield (
      "put_data",
      allocate(
        lambda: mjw.put_data(model, data, nworld=1, nconmax=1, njmax=32, njmax_nnz=512),
        lambda d: snapshot(d, ("qpos", "qLD")),
        repeats,
      ),
    )
  else:
    model = mujoco.MjModel.from_xml_string(pair_sensors(n) if name == "pairs" else sensors(n, "both"))

    def check(m):
      if name == "pairs":
        ids = m.sensor_collision_start_adr.numpy()
        np.testing.assert_array_equal(ids[: n * n], np.arange(n * n))
        np.testing.assert_array_equal(ids[n * n :], np.arange(n * n).reshape(n, n).T.ravel())
      return snapshot(
        m, ("nxn_geom_pair_filtered", "nxn_pairid_filtered", "sensor_collision_start_adr", "collision_sensor_adr")
      )

    yield "put_model", allocate(lambda: mjw.put_model(model), check, repeats)


def capture(fn, model, data, reference, moving, repeats, steps):
  """Record a CUDA graph once and time synchronous batches after a checked warm-up."""
  allocations = []
  empty = wp.empty

  def track(*args, **kwargs):
    array = empty(*args, **kwargs)
    allocations.append(array.size * wp.types.type_size_in_bytes(array.dtype))
    return array

  whole_step = fn == mjw.step
  fields = STATE if whole_step else ("sensordata",)
  if fn == mjw.com_vel:
    fields = ("cvel", "cdof_dot")
  if fn == smooth._rne_cacc_forward:
    fields = ("cacc",)
  qvel = np.broadcast_to(reference.qvel, (data.nworld, reference.qvel.size)).astype(np.float32).copy()

  def reset():
    if whole_step:
      mjw.reset_data(model, data)
      if moving:
        data.qvel.assign(qvel)
    else:
      data.sensordata.zero_()
    wp.synchronize()

  with mock.patch.object(wp, "empty", track), wp.ScopedCapture() as graph:
    fn(model, data)
  reset()
  h = hashlib.sha256()
  for i in range(steps):
    wp.capture_launch(graph.graph)
    if i in (0, 3, steps - 1):
      if np.any(data.overflow.numpy()):
        raise ValueError("Buffer overflow")
      for field in fields:
        digest(h, f"{i} {field}", getattr(data, field))
  if not whole_step and not moving:
    expected = np.broadcast_to(reference.sensordata, data.sensordata.shape)
    np.testing.assert_allclose(data.sensordata.numpy(), expected, rtol=2e-5, atol=1e-5)
  if whole_step and moving and not np.all(data.qpos.numpy()[:, 0] > 0):
    raise ValueError("The camera did not move")

  begin, end = wp.Event(enable_timing=True), wp.Event(enable_timing=True)
  samples, wall = [], []
  for _ in range(repeats):
    reset()
    t0 = time.perf_counter()
    wp.record_event(begin)
    for _ in range(steps):
      wp.capture_launch(graph.graph)
    wp.record_event(end)
    wp.synchronize_event(end)
    wall.append((time.perf_counter() - t0) * 1e6 / steps)
    samples.append(wp.get_event_elapsed_time(begin, end) * 1000 / steps)
    if np.any(data.overflow.numpy()):
      raise ValueError("Buffer overflow")
  return {**timing(samples), "wall_us": statistics.median(wall), "requested_bytes": sum(allocations), "check": h.hexdigest()}


def simulation(name, n, worlds, repeats, steps):
  if name == "shared":
    mjm = topology(name, n)
    mjd = mujoco.MjData(mjm)
    mjd.qvel[:] = 0.3 * np.sin(0.2 + np.arange(mjm.nv) * 0.1)
    mujoco.mj_forward(mjm, mjd)
    model = mjw.put_model(mjm)
    model.opt.deterministic = True
    data = mjw.put_data(mjm, mjd, nworld=worlds, nconmax=1, njmax=16)
    mjw.forward(model, data)
    for fn in (mjw.com_vel, smooth._rne_cacc_forward, mjw.step):
      yield fn.__name__, capture(fn, model, data, mjd, True, repeats, steps)
    return

  moving = name in CAMERAS
  xml = camera(n, name) if moving else sensors(n, name)
  mjm = mujoco.MjModel.from_xml_string(xml)
  mjd = mujoco.MjData(mjm)
  if moving:
    mujoco.mj_resetDataKeyframe(mjm, mjd, 0)
  mujoco.mj_forward(mjm, mjd)
  model = mjw.put_model(mjm)
  contacts, rows = (8, 32) if moving else (2 * n, 4 * n + 8)
  data = mjw.put_data(mjm, mjd, nworld=worlds, nconmax=contacts, njmax=rows)
  for fn in (mjw.sensor_pos if moving else mjw.sensor_acc, mjw.step):
    yield fn.__name__, capture(fn, model, data, mjd, moving, repeats, steps)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("suite", choices=CASES)
  parser.add_argument("output", type=Path)
  parser.add_argument("--reference", type=Path, help="Verify all selected results against the baseline JSON")
  parser.add_argument("--device", default="cuda:0", help="Use cpu for host-only setup measurements")
  parser.add_argument("--case", action="append")
  parser.add_argument("--size", type=int, action="append")
  parser.add_argument("--repeats", type=int, default=7)
  parser.add_argument("--steps", type=int, default=12)
  args = parser.parse_args()
  if args.repeats < 1 or args.steps < 4 or (args.suite in SIMULATIONS and not args.device.startswith("cuda")):
    parser.error("Choose positive repeats, at least four steps, and a CUDA device for graph timings.")
  wp.config.log_level = wp.LOG_WARNING
  wp.init()
  wp.set_device(args.device)
  print(f"Loaded {mjw.__file__} on {wp.get_device().name}", flush=True)
  reference = json.loads(args.reference.read_text()) if args.reference else None
  settings = {"suite": args.suite, "device": args.device, "repeats": args.repeats, "steps": args.steps}
  if reference and settings != reference["settings"]:
    raise ValueError("Use the same measurement settings on both revisions")
  results = {}
  with tempfile.TemporaryDirectory() as tmp:
    for name, sizes in CASES[args.suite].items():
      if args.case and name not in args.case:
        continue
      for n, worlds in sizes:
        if args.size and n not in args.size:
          continue
        measurements = (
          simulation(name, n, worlds, args.repeats, args.steps)
          if args.suite in SIMULATIONS
          else setup(name, n, worlds, args.repeats, Path(tmp))
        )
        for op, result in measurements:
          key = f"{name}/{n}/{worlds}/{op}"
          if reference:
            baseline = reference["results"][key]
            if baseline["check"] != result["check"]:
              raise ValueError(f"Different results for {key}")
          print(key, round(result["median_us"], 3), "us", flush=True)
          results[key] = result
          args.output.write_text(json.dumps({"settings": settings, "results": results}, indent=2) + "\n")
        gc.collect()
  if not results:
    parser.error("No matching cases selected")


if __name__ == "__main__":
  main()
