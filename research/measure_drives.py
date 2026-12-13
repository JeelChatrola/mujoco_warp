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

"""Compare GPU shared-target transmissions in two MuJoCo Warp source trees."""

import argparse
import csv
import hashlib
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

CASES = {
  "joint": [(16, 1024), (128, 512), (1024, 128), (4096, 32), (8192, 8)],
  "tendon": [(16, 1024), (128, 256), (1024, 16), (4096, 4), (8192, 4)],
}


def scene(kind, count):
  bodies = []
  tendons = []
  motors = []
  for i in range(count):
    bodies.append(f'<body pos="{0.017 * i:.7f} {i % 3 * 0.02} .1"><joint name="j{i}"/><geom/><site name="s{i}"/></body>')
    if kind == "tendon":
      tendons.append(f'<spatial name="t{i}"><site site="base"/><site site="s{i}"/></spatial>')
    target = f'tendon="t{i}"' if kind == "tendon" else f'joint="j{i}"'
    for gear in (1, -1):
      motors.append(f'<motor {target} armature=".01" damping=".05" gear="{gear}"/>')
  return f"""<mujoco>
    <option gravity="0 0 0" solver="CG" jacobian="sparse"><flag contact="disable"/></option>
    <size memory="128M"/>
    <default>
      <joint type="slide" axis="0 1 0" damping=".01"/>
      <geom size=".01" mass=".15" contype="0" conaffinity="0"/>
    </default>
    <worldbody><site name="base" pos="-.01 -.01 .1"/>{"".join(bodies)}</worldbody>
    <tendon>{"".join(tendons)}</tendon>
    <actuator>{"".join(motors)}</actuator>
  </mujoco>"""


def measure(kind, count, worlds):
  import mujoco
  import numpy as np
  import warp as wp

  import mujoco_warp as mjw

  wp.config.log_level = wp.LOG_WARNING
  wp.init()
  wp.set_device("cuda:0")
  xml = scene(kind, count)
  model = mujoco.MjModel.from_xml_string(xml)
  ref = mujoco.MjData(model)
  ref.qvel[:] = 0.15 * np.sin(0.8 + np.arange(model.nv))
  ref.ctrl[:] = np.sin(0.3 + np.arange(model.nu))
  mujoco.mj_forward(model, ref)
  m = mjw.put_model(model)
  m.opt.deterministic = False
  d = mjw.put_data(model, ref, nworld=worlds, nconmax=1, njmax=8)
  wp.synchronize()
  initial_bytes = wp.get_mempool_used_mem_current()
  initial = {key: wp.clone(getattr(d, key)) for key in ("qpos", "qvel", "qacc_warmstart", "ctrl")}
  inputs = hashlib.sha256(xml.encode())
  for value in initial.values():
    inputs.update(value.numpy().tobytes())

  def reset():
    mjw.reset_data(m, d)
    for key, value in initial.items():
      wp.copy(getattr(d, key), value)
    mjw.forward(m, d)
    wp.synchronize()

  results = {}
  for stage, function, fields in (
    ("passive", mjw.passive, ("qfrc_damper", "qfrc_passive")),
    ("crb", mjw.crb, ("M",)),
    ("step", mjw.step, ("qvel", "qpos", "qacc", "qfrc_damper", "qfrc_passive", "qfrc_actuator", "M", "qLD")),
  ):
    reset()
    function(m, d)
    wp.synchronize()
    with wp.ScopedCapture() as capture:
      function(m, d)
    reset()
    digest = hashlib.sha256()
    for _ in range(12):
      wp.capture_launch(capture.graph)
      if d.overflow.numpy().any():
        raise RuntimeError("Overflow during validation")
      for field in fields:
        values = getattr(d, field).numpy()
        if not np.isfinite(values).all():
          raise RuntimeError(f"Nonfinite {field}")
        digest.update(field.encode())
        digest.update(values.tobytes())
    begin = wp.Event(enable_timing=True)
    end = wp.Event(enable_timing=True)
    elapsed = []
    for _ in range(7):
      reset()
      wp.record_event(begin)
      for _ in range(12):
        wp.capture_launch(capture.graph)
      wp.record_event(end)
      wp.synchronize_event(end)
      elapsed.append(wp.get_event_elapsed_time(begin, end) * 1000 / 12)
      if d.overflow.numpy().any() or not np.isfinite(d.qpos.numpy()).all():
        raise RuntimeError("Invalid timed rollout")
    results[stage] = {
      "median_us": statistics.median(elapsed),
      "min_us": min(elapsed),
      "max_us": max(elapsed),
      "outputs": digest.hexdigest(),
    }
    del capture
  return {"stages": results, "inputs": inputs.hexdigest(), "model_data_bytes": initial_bytes}


def run(args):
  roots = [args.base.resolve(), args.candidate.resolve()]
  for root in roots:
    if not (root / "mujoco_warp/__init__.py").is_file():
      raise FileNotFoundError(f"No mujoco_warp package in {root}")
  writer = csv.writer(sys.stdout, lineterminator="\n")
  metrics = ["median_us", "min_us", "max_us", "model_data_bytes"]
  cols = [f"{label}_{key}" for key in metrics for label in ("base", "candidate")]
  writer.writerow(["model", "targets", "worlds", "stage", "speedup", *cols, "inputs", "outputs"])
  for kind, sizes in CASES.items():
    if args.kind and kind != args.kind:
      continue
    for count, worlds in sizes:
      if args.size and count not in args.size:
        continue
      print(f"Checking {kind} {count} x {worlds}", file=sys.stderr, flush=True)
      pair = []
      for root in roots:
        output = subprocess.check_output(
          [sys.executable, __file__, "--measure", kind, str(count), str(worlds)],
          env=dict(os.environ, PYTHONPATH=str(root)),
          text=True,
        )
        pair.append(json.loads(output.splitlines()[-1]))
      for stage in pair[0]["stages"]:
        a, b = (dict(r["stages"][stage], model_data_bytes=r["model_data_bytes"]) for r in pair)
        if pair[0]["inputs"] != pair[1]["inputs"] or a["outputs"] != b["outputs"]:
          raise ValueError(f"Different inputs or outputs for {kind} {count} x {worlds} {stage}")
        ratio = a["median_us"] / b["median_us"]
        data = [round(r[k], 6) for k in metrics for r in (a, b)]
        writer.writerow([kind, count, worlds, stage, round(ratio, 5), *data, pair[0]["inputs"], a["outputs"]])
      sys.stdout.flush()


if __name__ == "__main__":
  if sys.argv[1:2] == ["--measure"]:
    print(json.dumps(measure(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))))
  else:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--kind", choices=CASES)
    parser.add_argument("--size", type=int, action="append")
    run(parser.parse_args())
