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

"""Build inputs for the fork comparison using only the assets in this checkout."""

from dataclasses import dataclass
from dataclasses import replace
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

DATA = Path("mujoco_warp/test_data").resolve()
HUMANOIDS = Path("benchmarks/humanoid").resolve()


@dataclass(frozen=True)
class Case:
  """Fixed model, batch size, rollout length and buffer capacities."""

  worlds: int
  steps: int
  nconmax: int
  njmax: int
  readback: bool = False


CASES = {
  "independent-128": Case(32, 32, 256, 512),
  "independent-256": Case(8, 32, 512, 1024),
  "gripper-256": Case(32, 32, 512, 1024),
  "torus": Case(16, 12, 32, 128),
  "mug-depth": Case(16, 12, 64, 256),
  "terrain-depth": Case(16, 12, 32, 128),
  "aloha-depth": Case(16, 12, 128, 512),
  "adhesion": Case(4096, 64, 8, 32),
  "humanoid": Case(4096, 64, 24, 64),
  "mug": Case(16, 64, 64, 256),
  "aloha": Case(16, 64, 128, 512),
  "read-single": Case(1, 1, 24, 64, True),
  "read-humanoid": Case(8192, 1, 24, 64, True),
  "read-trio": Case(4096, 1, 100, 192, True),
}


def get_case(name, steps=None):
  """Override rollout length without changing single-call readback measurements."""
  case = CASES[name]
  return case if case.readback or steps is None else replace(case, steps=steps)


def _adhesion(count, gripper):
  """One suction pad per body. The gripper mounts the pads on vertical slides on a free base."""
  bodies = []
  actuators = []
  for i in range(count):
    joint = '<joint type="slide" axis="0 0 1" damping=".1"/>' if gripper else "<freejoint/>"
    bodies.append(f"""
      <body name="pad{i}" pos="{i % 16 * 0.03} {i // 16 * 0.03} .0095">
        {joint}
        <geom type="sphere" size=".01" mass=".02" contype="1" conaffinity="2"/>
      </body>""")
    actuators.append(f'<adhesion body="pad{i}" gain="1" ctrlrange="0 1"/>')
  assembly = "".join(bodies)
  if gripper:
    assembly = f"""
      <body name="base">
        <freejoint/><inertial mass=".5" pos="0 0 .1" diaginertia=".01 .01 .01"/>
        {assembly}
      </body>"""
  return f"""
    <mujoco model="suction">
      <option solver="CG" iterations="{50 if gripper else 10}" jacobian="sparse" cone="elliptic" timestep=".001"/>
      <worldbody>
        <geom type="plane" size="1 1 .01" contype="2" conaffinity="1"/>
        {assembly}
      </worldbody>
      <actuator>{"".join(actuators)}</actuator>
      <keyframe><key ctrl="{" ".join(["0.2"] * count)}"/></keyframe>
    </mujoco>"""


def _torus(mesh):
  """Use the shipped torus plugin and obstacle mesh in contact from the first step."""
  return f"""
    <mujoco>
      <extension><plugin plugin="mujoco.sdf.torus"><instance name="ring">
        <config key="radius1" value="0.35"/><config key="radius2" value="0.15"/>
      </instance></plugin></extension>
      <option gravity="0 0 -9.81" sdf_iterations="3" sdf_initpoints="10"/>
      <asset>
        <mesh name="torus"><plugin instance="ring"/></mesh>
        <mesh name="obstacle" file="{DATA / "collision_sdf/asset" / mesh}"/>
      </asset>
      <worldbody>
        <body pos="0 .05 .5" euler="90 0 0">
          <freejoint/>
          <geom type="sdf" mesh="torus"><plugin instance="ring"/></geom>
        </body>
        <geom type="mesh" mesh="obstacle" euler="90 0 0"/>
      </worldbody>
    </mujoco>"""


def _terrain():
  """A free body carrying an oblique depth camera above a 256 by 256 height field."""
  r, c = np.mgrid[-1:1:256j, -1:1:256j]
  z = 0.5 + 0.22 * np.cos(13 * r + 1.75 * np.sin(c * 2)) + 0.23 * np.sin(c * 17 + r) + 0.05 * np.cos(r * 36 + c * 2)
  elevation = " ".join(f"{v:.5f}" for v in z.flat)
  return f"""
    <mujoco>
      <asset><hfield name="h" nrow="256" ncol="256" size="5 5 1.2 .2" elevation="{elevation}"/></asset>
      <worldbody>
        <geom type="hfield" hfield="h"/>
        <body pos="-3 -3 1.85">
          <freejoint/><geom type="box" size=".15 .15 .05"/>
          <camera name="forward" xyaxes=".707107 -.707107 0 .24 .24 .94" pos="0 0 .1" fovy="45" resolution="64 48"/>
        </body>
      </worldbody>
      <sensor><rangefinder camera="forward" data="depth"/></sensor>
    </mujoco>"""


def _depth(scene, camera_name):
  root = ET.parse(scene).getroot()
  for asset in root.iterfind(".//*[@file]"):
    asset.set("file", str(scene.parent / asset.get("file")))
  camera = root.find(f".//camera[@name='{camera_name}']") if camera_name else root.find(".//camera")
  name = camera_name or "depth"
  camera.set("name", name)
  camera.set("resolution", "64 48")
  ET.SubElement(ET.SubElement(root, "sensor"), "rangefinder", camera=name, data="depth")
  return ET.tostring(root, encoding="unicode")


def scene_path(name, output):
  """Return the stock scene or materialize a generated scene for both benchmark tools."""
  if name in ("humanoid", "read-single", "read-humanoid"):
    return HUMANOIDS / "humanoid.xml"
  if name == "adhesion":
    return DATA / "actuation/adhesion.xml"
  if name == "read-trio":
    return HUMANOIDS / "three_humanoids.xml"
  if name in ("aloha", "mug"):
    return DATA / ("aloha_pot/scene.xml" if name == "aloha" else "mug/mug.xml")
  if name == "terrain-depth":
    xml = _terrain()
  elif name in ("torus", "torus-die"):
    xml = _torus("spot.obj" if name == "torus" else "die.obj")
  elif name in ("mug-depth", "aloha-depth"):
    xml = _depth(scene_path(name.removesuffix("-depth"), output), "overhead_cam" if name == "aloha-depth" else None)
  else:
    kind, count = name.split("-")
    xml = _adhesion(int(count), kind == "gripper")
  path = output / f"{name}.xml"
  path.write_text(xml)
  return path
