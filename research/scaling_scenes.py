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

"""Self-contained stress models for comparing scene scaling."""

from scenes import _adhesion


def free_bodies(count):
  """Keep only the independently moving bodies and their plane."""
  return _adhesion(count, False).split("<actuator>")[0] + "</mujoco>"


def block_mass(count):
  """Independent 8-DOF trees with a nontrivial sparse Cholesky factor."""
  return f"""<mujoco>
      <option solver="CG" jacobian="sparse"/>
      <size memory="512M"/>
      <default><geom size=".08" contype="0" conaffinity="0"/></default>
      <worldbody><replicate count="{count}" offset=".8 0 0">
        <body><freejoint/><geom/>
        <body pos=".2 0 0"><joint/><geom pos=".05 0 0"/></body>
        <body pos="-.2 0 0"><joint axis="0 1 0"/><geom pos="-.05 0 0"/></body></body>
      </replicate></worldbody></mujoco>"""


def pair_sensors(count):
  """Two distance requests on the same set of pairs in opposite orders."""
  bodies = "".join(
    f"""
        <body name="{body}" pos="0 {i} 0"><freejoint/>
          <replicate count="{count}" offset=".025 0 0"><geom size=".01"/></replicate>
        </body>"""
    for i, body in enumerate("ab")
  )
  return f"""<mujoco>
      <worldbody>{bodies}</worldbody>
      <sensor><distance body1="a" body2="b" cutoff=".5"/>
        <normal body1="b" body2="a" cutoff=".5"/></sensor>
    </mujoco>"""


def sensors(count, kind):
  """One contact per free body and one or two matching sensors."""
  bodies = []
  probes = []
  for i in range(count):
    bodies.append(f"""
          <body name="b{i}" pos="{0.03 * (i % 32)} {0.03 * (i // 32)} .0095">
            <freejoint/><geom size=".01" name="g{i}" mass=".02" contype="1" conaffinity="2"/>
            <site name="s{i}" size=".013"/>
          </body>""")
    if kind != "contact":
      probes.append(f'<touch site="s{i}"/>')
    if kind != "touch":
      probes.append(f'<contact body1="b{i}" geom2="floor" data="found force torque pos"/>')
  return f"""
    <mujoco>
      <option solver="CG" jacobian="sparse" cone="elliptic" timestep=".001" iterations="10"/>
      <size memory="256M"/>
      <worldbody>
        <geom name="floor" type="plane" size="2 2 .01" contype="2" conaffinity="1"/>
        {"".join(bodies)}
      </worldbody>
      <sensor>{"".join(probes)}</sensor>
    </mujoco>"""


def camera(n, kind):
  """A moving depth sensor scanning a grid, a stack of boxes or a single plane."""
  projection = "orthographic" if kind == "ortho" else "perspective"
  fovy = 2 if kind == "ortho" else 55
  fields = "dist"
  resolution = "127 95"
  dx = 2 / n
  objects = f"""
      <geom type="plane" size="0 0 .1"/>
      <replicate count="{n}" offset="0 {dx} 0">
        <replicate count="{n}" offset="{dx} 0 0">
          <geom pos="{-1 + dx / 2} {-1 + dx / 2} .2" size="{dx * 0.37}"/>
        </replicate>
      </replicate>"""
  if kind == "boxes":
    objects = objects.replace(f'size="{dx * 0.37}"', f'type="box" size="{dx * 0.37} {dx * 0.37} .02"')
  if kind == "walls":
    objects = f"""<replicate count="{n}" offset=".02 0 0">
          <geom type="box" size=".005 .7 .04"/></replicate>"""
  if kind == "stack":
    objects = f"""<replicate count="{n}" offset="0 0 -.01">
          <geom type="box" size=".9 .9 .04"/></replicate>"""
  if kind == "plane":
    objects = '<geom type="plane" size="0 0 .1"/>'
    resolution = {480: "640 480", 1080: "1920 1080"}[n]
    fields = "dist normal depth"
  return f"""
    <mujoco>
      <size memory="256M"/>
      <option gravity="0 0 0"><flag contact="disable"/></option>
      <worldbody>
        {objects}
        <body pos="0 0 2">
          <joint type="slide" axis="1 0 0"/><geom size=".01"/>
          <camera name="depth" projection="{projection}" resolution="{resolution}" fovy="{fovy}"/>
        </body>
      </worldbody>
      <sensor><rangefinder camera="depth" data="{fields}"/></sensor>
      <keyframe><key qvel=".5"/></keyframe>
    </mujoco>"""
