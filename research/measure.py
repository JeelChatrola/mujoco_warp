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

"""Measure one revision in a fresh process. Run benchmark.py to compare both revisions."""

import argparse
import gc
import inspect
import json
import operator
import re
import statistics
import time
from pathlib import Path

import mujoco
import numpy as np
import warp as wp
from scenes import CASES
from scenes import get_case
from scenes import scene_path

import mujoco_warp as mjw
from mujoco_warp.test_data.collision_sdf.utils import register_sdf_plugins

FIELDS = ("time", "qpos", "qvel", "qacc", "qfrc_constraint", "qfrc_actuator", "qfrc_smooth", "sensordata", "nacon", "nefc")


def _state(d):
  return {name: getattr(d, name).numpy() for name in FIELDS}


def _step(mjm, mjd, case, samples):
  m = mjw.put_model(mjm)
  d = mjw.put_data(mjm, mjd, nworld=case.worlds, nconmax=case.nconmax, njmax=case.njmax)
  with wp.ScopedCapture() as capture:
    mjw.step(m, d)

  def reset():
    if mjm.nkey:
      mjw.reset_data_keyframe(m, d, 0)
    else:
      mjw.reset_data(m, d)
    wp.synchronize()

  # Rehearse the entire rollout, checking for overflows and non-finite states outside timing.
  reset()
  contacts = []
  for _ in range(case.steps):
    wp.capture_launch(capture.graph)
    if np.any(d.overflow.numpy()) or not np.isfinite(d.qpos.numpy()).all():
      raise RuntimeError("Overflow or non-finite position")
    contacts.append(int(d.nacon.numpy()[0]))
  ref = _state(d)
  if not all(np.isfinite(a).all() for a in ref.values()):
    raise RuntimeError("Non-finite output")

  start, end = (wp.Event(enable_timing=True) for _ in range(2))
  times, wall = [], []
  for _ in range(samples):
    reset()
    t0 = time.perf_counter()
    wp.record_event(start)
    for _ in range(case.steps):
      wp.capture_launch(capture.graph)
    wp.record_event(end)
    wp.synchronize_event(end)
    wall.append(1000 * (time.perf_counter() - t0) / case.steps)
    times.append(wp.get_event_elapsed_time(start, end) / case.steps)
    if np.any(d.overflow.numpy()) or not np.isfinite(d.qpos.numpy()).all():
      raise RuntimeError("Invalid timed rollout")
  return dict(ms=times, wall_ms=wall, contacts=contacts), ref


def _host_state(model, result):
  # Capture every output named by get_data_into. Do not compare unused sparse storage.
  fields = set(re.findall(r"result\.((?:contact\.)?\w+)", inspect.getsource(mjw.get_data_into)))
  # The arena can contain arbitrary bytes for fields get_data_into never touches.
  fields.discard("ifrc_smooth")  # only inspected for its capacity
  if not model.nflex:
    fields -= {"contact.elem", "contact.vert", "contact.flex"}
  if not mujoco.mj_isSparse(model):
    fields -= {"efc_J_colind", "efc_J_rownnz", "efc_J_rowadr"}
  if model.opt.integrator != mujoco.mjtIntegrator.mjINT_DISCRETE:
    fields -= {"efm_active", "efm_c", "efm_diag"}
  state = {}
  for key in sorted(fields):
    item = operator.attrgetter(key)(result)
    if item is not None and np.size(item):
      state[key] = np.asarray(item)
  if mujoco.mj_isSparse(model) and result.nefc:
    count = int(result.efc_J_rownnz.sum())
    for name in ("efc_J", "efc_J_colind"):
      state[name] = state[name][:count]
  return state


def _read(mjm, mjd, case, samples):
  mujoco.mj_forward(mjm, mjd)
  d = mjw.put_data(mjm, mjd, nworld=case.worlds, nconmax=case.nconmax, njmax=case.njmax)
  d.time.assign(np.arange(case.worlds, dtype=np.float32))
  result = mujoco.MjData(mjm)
  index = case.worlds - 1
  for _ in range(3):
    mjw.get_data_into(result, mjm, d, world_id=index)
  wp.synchronize()
  times = []
  for _ in range(samples):
    t0 = time.perf_counter()
    mjw.get_data_into(result, mjm, d, world_id=index)
    times.append(1000 * (time.perf_counter() - t0))
  if result.time != index or result.ncon != mjd.ncon or result.nefc != mjd.nefc or np.any(d.overflow.numpy()):
    raise RuntimeError("Unexpected readback or overflow")
  return dict(ms=times, contacts=[result.ncon]), _host_state(mjm, result)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("source", type=Path)
  parser.add_argument("out", type=Path)
  parser.add_argument("samples", type=int)
  parser.add_argument("cases", nargs="+", choices=CASES)
  parser.add_argument("--steps", type=int)
  args = parser.parse_args()
  if Path(mjw.__file__).resolve().parent != args.source.resolve() / "mujoco_warp":
    raise RuntimeError(f"Wrong source tree loaded from {mjw.__file__}")
  wp.config.log_level = wp.LOG_WARNING
  wp.init()
  wp.set_device("cuda:0")
  if "torus" in args.cases:
    register_sdf_plugins(mjw)
  args.out.mkdir(parents=True, exist_ok=True)
  meta = dict(device=wp.get_device().name, warp=wp.__version__, mujoco=mujoco.__version__)
  (args.out / "device.json").write_text(json.dumps(meta))
  for name in args.cases:
    case = get_case(name, args.steps)
    path = scene_path(name, args.out.parent)
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    if model.nkey:
      mujoco.mj_resetDataKeyframe(model, data, 0)
    run = _read if case.readback else _step
    metrics, arrays = run(model, data, case, args.samples)
    np.savez(args.out / f"{name}.npz", **arrays)
    (args.out / f"{name}.json").write_text(json.dumps(metrics))
    print(f"{args.out.name:10} {name:18} {statistics.median(metrics['ms']):10.5f} ms", flush=True)
    del model, data, arrays
    gc.collect()
    wp.synchronize()


if __name__ == "__main__":
  main()
