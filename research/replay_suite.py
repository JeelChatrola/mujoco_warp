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

"""Run each robot in its own process, recording one JSON file per case."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

SHORT = (
  ("humanoid", 1024, 0),
  ("trio", 1, 0),
  ("trio", 32, 0),
  ("trio", 128, 0),
  ("trio", 256, 0),
  ("trio_force", 256, 0),
  ("g1", 512, 0),
  ("g1", 512, 50),
  ("hand", 256, 0),
  ("g1_terrain", 128, 0),
)
LONG = (
  ("humanoid", 1024, 0),
  ("g1", 512, 0),
  ("hand", 256, 0),
  ("trio_force", 128, 0),
  ("g1_terrain", 128, 0),
  ("g1", 512, 50),
)
CAPACITY = (
  ("g1", 8192, 0),
  ("trio", 8192, 0),
  ("trio_force", 4096, 0),
  ("humanoid", 16384, 0),
  ("g1", 16384, 0),
  ("g1", 32768, 0),
  ("g1", 65536, 0),
  ("hand", 8192, 0),
)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("suite", choices=("short", "long", "capacity"))
  parser.add_argument("output", type=Path)
  parser.add_argument("--assets", type=Path, default=Path("/tmp/benchmark_assets"))
  args = parser.parse_args()
  args.output.mkdir(parents=True, exist_ok=False)
  script = Path(__file__).with_name("measure_robots.py")
  cases = {"short": SHORT, "long": LONG, "capacity": CAPACITY}[args.suite]
  commands = [(case, True) for case in cases]
  if args.suite == "short":
    commands += [(case, False) for case in (SHORT[4], SHORT[0], SHORT[6])]
  for (name, worlds, frame), deterministic in commands:
    mode = "det" if deterministic else "default"
    result = args.output / f"{name}-{worlds}-{frame}-{mode}.json"
    cmd = [sys.executable, str(script), name, str(worlds), str(result), "--assets", str(args.assets), "--frame", str(frame)]
    if deterministic:
      cmd.append("--deterministic")
    if args.suite == "long":
      cmd += ["--steps", "64", "--repeats", "5"]
    subprocess.run(cmd, check=True)
  if args.suite == "capacity":
    data = [json.loads(path.read_text()) for path in args.output.glob("*.json")]
    data.sort(key=lambda x: (x["scene"], x["worlds"]))
    args.output.with_suffix(".json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
  main()
