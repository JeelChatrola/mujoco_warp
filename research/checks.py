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

"""Extra checks for the evaluation branch, run by benchmark.py --verify."""

import argparse
import gc
import itertools
import json
import weakref
from pathlib import Path

import mujoco
import numpy as np
import warp as wp
from scenes import scene_path
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

import mujoco_warp as mjw
from mujoco_warp._src import render_optix
from mujoco_warp._src.types import vec6
from mujoco_warp.test_data.collision_sdf.utils import register_sdf_plugins

TERRAINS = [(13, 19, 0, 1), (65, 257, 0, 1), (137, 249, 35, 3), (5, 512, 0, 2), (512, 4, 0, 10), (256, 256, 0, 1)]
WEDGE = np.array([[0.0, 0.0, -0.3], [0.2, 0.0, -0.2], [-0.2, 0.0, -0.2], [-0.1, -0.2, -0.2], [0.0, -0.2, -0.2]])


def _cast(m, d, start, direction, groups):
  n = start.shape[1]
  dist = wp.full((2, n), wp.inf, dtype=float)
  ids = wp.full((2, n), -2, dtype=int)
  normal = wp.full((2, n), wp.vec3(wp.inf), dtype=wp.vec3)
  p, v = wp.array(start, dtype=wp.vec3), wp.array(direction, dtype=wp.vec3)
  mjw.rays(m, d, p, v, groups, True, wp.full(n, -1, dtype=int), dist, ids, normal)
  return {"distance": dist.numpy(), "id": ids.numpy(), "normal": normal.numpy()}


def _rays(scene, out, baseline):
  rng = np.random.default_rng(8747)
  n = 8192 if scene == "mug" else 32768
  terrain = isinstance(scene, tuple)
  if terrain:
    rows, cols, rotation, aspect = scene
    size = np.array([1.0, 1.0 / aspect, 0.38])
    shift = np.zeros(3)
    model = mujoco.MjModel.from_xml_string(f"""
      <mujoco>
        <asset><hfield name="h" nrow="{rows}" ncol="{cols}" size="1 {1 / aspect} .38 .1"/></asset>
        <worldbody><geom type="hfield" hfield="h" euler="0 {rotation} 0"/></worldbody>
      </mujoco>""")
    model.hfield_data[:] = rng.random(rows * cols).astype(np.float32)
  else:
    model = mujoco.MjModel.from_xml_path(str(scene_path(scene, out)))
    size = np.array([0.06, 0.06, 0.06] if scene == "mug" else [0.65, 0.5, 0.6])
    shift = np.array([0.0, 0.0, 0.036 if scene == "mug" else 0.2])
  host = mujoco.MjData(model)
  if model.nkey:
    mujoco.mj_resetDataKeyframe(model, host, 0)
  mujoco.mj_forward(model, host)
  m, d = mjw.put_model(model), mjw.put_data(model, host, nworld=2)
  origin = (rng.uniform(-1.65, 1.65, (2, n, 3)) * size + shift).astype(np.float32)
  target = (rng.uniform(-0.95, 0.95, (2, n, 3)) * size + shift).astype(np.float32)
  direction = target - origin
  for i in range(3):
    direction[:, i::9, i] = 0
  direction[:, 3::9, :2] = 0
  direction[:, 4::9, 1:] = 0
  direction[:, 5::9, ::2] = 0
  direction[:, 6::9, 0] = 1e-10
  direction[:, 7::9, 1] = 1e-8
  direction *= rng.uniform(0.01, 10, (2, n, 1)).astype(np.float32)
  if terrain:
    indices = rng.integers(1, min(rows, cols) - 1, (2, n // 9, 2))
    origin[:, : n // 9, :2] = (indices * 2 / np.array([cols - 1, rows - 1]) - 1) * size[:2]
    origin[:, : n // 9, 2] = 1
    direction[:, : n // 9] = [0.0, 0.0, -1.0]

  groups = vec6(-1, -1, -1, -1, -1, -1)
  actual = _cast(m, d, origin, direction, groups)
  path = out / f"rays-{scene}.npz"
  if baseline:
    np.savez(path, **actual)
    return
  with np.load(path) as ref:
    np.testing.assert_array_equal(ref["distance"], actual["distance"])
    changed = actual["id"] != ref["id"]
    different_normal = np.any(actual["normal"] != ref["normal"], axis=-1)
    np.testing.assert_array_equal(different_normal[~changed], False)
    if terrain:
      np.testing.assert_array_equal(changed, False)
    else:
      m.mesh_bvhadr.fill_(-1)
      flat = _cast(m, d, origin, direction, groups)
      for field in actual:
        np.testing.assert_array_equal(flat[field], actual[field])
      # Verify both competing hits in isolation, including their original normals.
      np.testing.assert_array_less(actual["id"][changed], ref["id"][changed])
      for source in (ref, actual):
        for geom in np.unique(source["id"][changed]):
          m.geom_group.assign((np.arange(model.ngeom) != geom).astype(np.int32))
          select = changed & (source["id"] == geom)
          isolated = _cast(m, d, origin[select][None], direction[select][None], vec6(1, 0, 0, 0, 0, 0))
          for field in actual:
            np.testing.assert_array_equal(isolated[field][0], source[field][select])
    return dict(rays=2 * n, equal_depth_ties=int(changed.sum()), changed_normals=int(different_normal.sum()))


def _mesh_replay(out, baseline):
  """Exercise two poses where inlining traversal changed contact depths on the RTX 5070 Ti."""
  poses = np.array(
    [
      [0.19548057, 0.037190814, 0.44144997, 0.72100943, 0.6688595, 0.09568817, -0.15367578],
      [0.19548059, 0.03719081, 0.44144997, 0.72100943, 0.6688595, 0.09568817, -0.1536758],
    ],
    dtype=np.float32,
  )
  # Perturb every component by up to one unit in the last place, including both unmodified poses.
  offsets = np.array(list(itertools.product((-1, 0, 1), repeat=7)), dtype=np.float32)
  positions = poses[:, None] + np.spacing(poses[:, None]) * offsets
  positions = np.unique(positions.reshape(-1, 7), axis=0)
  model = mujoco.MjModel.from_xml_path(str(scene_path("torus", out)))
  m = mjw.put_model(model)
  d = mjw.make_data(model, nworld=len(positions), nconmax=32, njmax=128)
  d.qpos.assign(positions)

  def contacts():
    mjw.fwd_kinematics(m, d)
    mjw.collision(m, d)
    if d.overflow.numpy().any():
      raise RuntimeError("Overflow in mesh contact replay")
    n = int(d.nacon.numpy()[0])
    ids = d.contact.worldid.numpy()[:n]
    if len(np.unique(ids)) != len(positions):
      raise RuntimeError("Missing contacts in mesh replay")
    dist = d.contact.dist.numpy()[:n]
    pos = d.contact.pos.numpy()[:n]
    frame = d.contact.frame.numpy()[:n].reshape(n, 9)
    return np.column_stack([ids, dist, pos, frame])[np.lexsort((pos[:, 0], dist, ids))]

  current = contacts()
  target = out / "mesh-replay.npy"
  if baseline:
    np.save(target, current)
    return
  m.mesh_bvhadr.fill_(-1)
  np.testing.assert_array_equal(current, contacts())
  reference = np.load(target)
  np.testing.assert_array_equal(current[:, 0], reference[:, 0])
  np.testing.assert_allclose(current[:, 1:], reference[:, 1:], atol=1e-5, rtol=0)
  return dict(poses=len(positions), contacts=len(current), max_error=float(np.max(np.abs(current - reference))))


def _rollout(path, gripper, flat=False):
  model = mujoco.MjModel.from_xml_path(str(path))
  host = mujoco.MjData(model)
  if model.nkey:
    mujoco.mj_resetDataKeyframe(model, host, 0)
  m = mjw.put_model(model)
  m.opt.deterministic = mjw.DeterminismType.ALL
  if flat:
    m.mesh_bvhadr.fill_(-1)
  worlds, steps, contacts, rows = (2, 16, 128, 256) if gripper else (1, 128, 32, 128)
  d = mjw.put_data(model, host, nworld=worlds, nconmax=contacts, njmax=rows)
  with wp.ScopedCapture() as graph:
    mjw.step(m, d)
  fields = ("qpos", "qvel", "qacc", "qfrc_constraint", "qfrc_actuator", "nacon", "nefc")
  states = {k: [] for k in fields}
  for _ in range(steps):
    wp.capture_launch(graph.graph)
    if d.overflow.numpy().any():
      raise RuntimeError("Overflow in deterministic rollout")
    for key in fields:
      states[key].append(getattr(d, key).numpy().copy())
    if not gripper:
      n = int(states["nacon"][-1][0])
      for key in ("dist", "frame", "pos"):
        values = getattr(d.contact, key).numpy()
        values[n:] = 0
        states.setdefault(key, []).append(values.copy())
  return {k: np.stack(v) for k, v in states.items()}


def _determinism(name, out, baseline):
  path = scene_path(name, out)
  gripper = name.startswith("gripper")
  actual = _rollout(path, gripper)
  target = out / f"reference-{name}.npz"
  if baseline:
    np.savez(target, **actual)
    return
  with np.load(target) as ref:
    exhaustive = ref if gripper else _rollout(path, gripper, flat=True)
    for field in actual:
      np.testing.assert_array_equal(actual[field], exhaustive[field])
    for field in ("nacon", "nefc"):
      np.testing.assert_array_equal(actual[field], ref[field])
    return {key: float(np.max(np.abs(ref[key] - value))) for key, value in actual.items()}


def _pair(a, b, nworld, boxes=0):
  def shape(v, i, box):
    if box:
      return "", '<geom type="box" size=".15 .075 .05" gap=".002"/>'
    vertices = " ".join(map(str, v.ravel()))
    return f'<mesh name="v{i}" vertex="{vertices}"/>', f'<geom type="mesh" mesh="v{i}" gap=".002"/>'

  mesh1, geom1 = shape(a, 0, boxes >= 1)
  mesh2, geom2 = shape(b, 1, boxes == 2)
  model = mujoco.MjModel.from_xml_string(f"""
    <mujoco>
      <option cone="elliptic"/>
      <asset>{mesh1}{mesh2}</asset>
      <worldbody>
        <body><freejoint/>{geom1}</body>
        <body pos=".2 0 0"><freejoint/>{geom2}</body>
      </worldbody>
    </mujoco>""")
  return mjw.put_model(model), mjw.put_data(model, mujoco.MjData(model), nworld=nworld, nconmax=8, njmax=40)


def _planes(a, b):
  # Translating B by p gives an overlap exactly when p lies inside A minus B.
  return ConvexHull((a[:, None, :] - b[None, :, :]).reshape(-1, 3)).equations


def _distances(m, d, planes, delta, rotation, offset):
  q = d.qpos.numpy()
  q[:, :3] = offset
  q[:, 7:10] = q[:, :3] + delta
  q[:, 10:14] = np.roll(rotation.as_quat(), 1)
  d.qpos.assign(q)
  mjw.fwd_position(m, d)
  if d.overflow.numpy().any():
    raise RuntimeError("Contact buffer overflow")
  count = int(d.nacon.numpy()[0])
  depth = np.full(len(delta), 0.002)
  np.minimum.at(depth, d.contact.worldid.numpy()[:count], d.contact.dist.numpy()[:count])
  # For interior points, the largest signed plane value is the negative penetration depth.
  expected = np.max(delta @ planes[:, :3].T + planes[:, 3], axis=1)
  return np.column_stack((expected, depth))


def _wedge():
  n = 4096
  rng = np.random.default_rng(32776)
  m, d = _pair(WEDGE, WEDGE, n)
  planes = _planes(WEDGE, WEDGE)
  for mode in ("x", "y", "z", "translation", "random", "face", "line", "diagonal"):
    delta = np.zeros((n, 3))
    offset = [0.0, float(mode == "translation"), 0.5]
    if mode in ("random", "face"):
      delta = rng.uniform(-1, 1, (n, 3)) * [0.42, 0.22, 0.12 if mode == "random" else 0.0]
    elif mode in ("line", "diagonal"):
      delta[:, 0] = np.linspace(-1, 1, n) * (0.21 if mode == "line" else 0.24)
      if mode == "line":
        delta[:, 1] = delta[:, 0]
      else:
        delta[:, 2] = -0.5 * delta[:, 0]
    else:
      axis = 0 if mode == "translation" else "xyz".index(mode)
      delta[:, axis] = np.linspace(-1, 1, n) * [0.42, 0.22, 0.12][axis]
    yield _distances(m, d, planes, delta, Rotation.identity(), offset)


def _box_grid():
  box = np.array(list(itertools.product((-1, 1), repeat=3))) * [0.15, 0.075, 0.05]
  grid = np.array(list(itertools.product(range(1, 13), repeat=3)))
  delta = np.vstack(([[0.29992, 0, 0], [0.30008, 0, 0]], grid * 0.001, grid * 0.0001))
  m, d = _pair(box, box, len(delta))
  yield _distances(m, d, _planes(box, box), delta, Rotation.identity(), [0.0, 0.0, 0.0])


def _mixed(name):
  seed = {"mixed": 38917, "extended": 5652343, "near_contact": 90098}[name]
  rng = np.random.default_rng(seed)
  if name == "mixed":
    n, angles = 2048, (0.0, np.pi / 2, 1e-4, 0.2546, 1.02)
  else:
    n, angles = 4096, (0.0, np.pi / 2, 2e-5, 5e-4, 0.023, 0.8776, 1.388, 1.55)
  v = WEDGE - WEDGE.mean(0)
  box = np.array(list(itertools.product((-1, 1), repeat=3))) * [0.15, 0.075, 0.05]
  p = rng.normal(size=(20, 3)) * 0.075
  p -= p.mean(0)
  pairs = [(v, v, 0), (p, p, 0), (box, box, 0), (box, box, 2), (box, v, 1), (p, v, 0), (v, box, 0), (box, p, 1)]
  for a, b, boxes in pairs:
    m, d = _pair(a, b, n, boxes)
    for angle in angles:
      axis = np.array([1.0, 0.0, 0.0]) if angle >= 1.5 else np.array([2.0, 3.0, 1.0]) / np.sqrt(14)
      rotation = Rotation.from_rotvec(angle * axis)
      planes = _planes(a, rotation.apply(b))
      normal, offset = planes[:, :3], planes[:, 3]
      direction = rng.normal(size=(n, 3))
      direction[: n // 4] = np.eye(3)[np.arange(n // 4) % 3]
      direction[n // 4 : n // 2] = normal[np.arange(n // 4) % len(normal)]
      direction /= np.linalg.norm(direction, axis=1, keepdims=True)
      radius = 1.0 / np.max((direction @ normal.T) / -offset, axis=1)
      if name == "near_contact":
        amount = rng.uniform(-1e-5, 1e-5, n)
        amount[:128], amount[128:256], amount[256:512] = 1e-7, 2.5e-7, 7.5e-7
        amount[512:640], amount[640:768], amount[768:1024] = -1e-7, -2.5e-7, -7.5e-7
      else:
        amount = rng.uniform(-0.12, 0.0004, n)
        offsets = (0.00015, -0.00008, -3e-6, 3e-6, 0.0) if name == "mixed" else (0.0001, -0.00008, -3e-5, 3e-5, -1.2e-6)
        for i, fixed in enumerate(offsets):
          amount[i::8] = fixed
      yield _distances(m, d, planes, (radius + amount)[:, None] * direction, rotation, [0.0, 0.0, 0.0])


def _convex(name, out, baseline):
  path = out / f"{name}.npy"
  cases = {"wedge": _wedge, "box_grid": _box_grid}
  rows = cases[name]() if name in cases else _mixed(name)
  expected, actual = np.vstack(list(rows)).T
  if baseline:
    np.save(path, actual)
    return
  ref = np.load(path)
  tol = 1e-6 if name == "near_contact" else 1e-5
  inside = expected < -tol
  outside = expected > tol
  changed = np.abs(actual - ref) > 1e-6
  worse = changed & (expected <= 0) & (np.abs(actual - expected) > np.abs(ref - expected) + 1e-6)
  if not np.isfinite(actual).all() or worse.any() or np.any(actual[outside] < 0):
    raise RuntimeError(f"Depth regression in {name}")
  if name in ("wedge", "box_grid"):
    np.testing.assert_allclose(actual[inside], expected[inside], atol=tol, rtol=0)
  return dict(
    placements=len(ref),
    penetration_threshold=tol,
    base_false_overlaps=int((outside & (ref < 0)).sum()),
    patch_false_overlaps=int((outside & (actual < 0)).sum()),
    penetrating=int(inside.sum()),
    changed=int(changed.sum()),
    closer=int((changed & (np.abs(actual - expected) < np.abs(ref - expected))).sum()),
    base_missed=int((inside & (ref >= 0)).sum()),
    patch_missed=int((inside & (actual >= 0)).sum()),
    base_depth_errors=int((inside & (np.abs(ref - expected) > 1e-5)).sum()),
    patch_depth_errors=int((inside & (np.abs(actual - expected) > 1e-5)).sum()),
    max_abs_depth_error=float(np.max(np.abs(actual[inside] - expected[inside]))),
  )


def _optix(out, baseline):
  """Repeatedly render and drop the context while Python cycle collection is paused."""
  if render_optix.get_wo() is None:
    return {"skipped": "warp-optix unavailable"}
  model = mujoco.MjModel.from_xml_string("""
    <mujoco>
      <worldbody>
        <light pos="0 0 2"/>
        <camera pos="0 -2 0" xyaxes="1 0 0 0 0 1"/>
        <geom size=".2" rgba="1 0 0 1"/>
      </worldbody>
    </mujoco>""")
  host = mujoco.MjData(model)
  mujoco.mj_forward(model, host)
  m, d = mjw.put_model(model), mjw.put_data(model, host, nworld=1)

  def render():
    rc = mjw.create_render_context(model, cam_res=(320, 240), render_rgb=True, render_depth=True, backend="optix")
    refs = weakref.ref(rc), weakref.ref(rc.optix)
    mjw.render(m, d, rc)
    wp.synchronize()
    return refs

  render()
  gc.collect()
  enabled = gc.isenabled()
  gc.disable()
  try:
    refs = [render() for _ in range(8)]
    counts = [sum(ref() is not None for ref in group) for group in zip(*refs, strict=True)]
  finally:
    if enabled:
      gc.enable()
    gc.collect()
  path = out / "optix.json"
  if baseline:
    path.write_text(json.dumps(counts))
    return
  if any(counts):
    raise RuntimeError(f"OptiX context retained after rendering: {counts}")
  return dict(renders=len(refs), base_retained=json.loads(path.read_text()), patch_retained=counts)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("source", type=Path)
  parser.add_argument("output", type=Path)
  parser.add_argument("--baseline", action="store_true")
  args = parser.parse_args()
  if Path(mjw.__file__).resolve().parent != args.source.resolve() / "mujoco_warp":
    raise RuntimeError(f"Wrong source tree loaded from {mjw.__file__}")
  wp.config.log_level = wp.LOG_WARNING
  wp.init()
  wp.set_device("cuda:0")
  register_sdf_plugins(mjw)
  args.output.mkdir(parents=True, exist_ok=True)
  report = {}
  for name in ("mug", "aloha", *TERRAINS):
    report[str(name)] = _rays(name, args.output, args.baseline)
  report["mesh_replay"] = _mesh_replay(args.output, args.baseline)
  for name in ("torus", "torus-die", "gripper-64"):
    report[name] = _determinism(name, args.output, args.baseline)
  for name in ("wedge", "box_grid", "mixed", "extended", "near_contact"):
    report[name] = _convex(name, args.output, args.baseline)
  report["optix"] = _optix(args.output, args.baseline)
  if not args.baseline:
    (args.output / "checks.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(args.output / "checks.json")


if __name__ == "__main__":
  main()
