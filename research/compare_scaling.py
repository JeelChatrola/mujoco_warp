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

"""Compare complete benchmark suites saved as PREFIX-steps.json, PREFIX-setup.json, etc."""

import argparse
import csv
import json
import sys
from pathlib import Path

SUITES = ("steps", "stress", "setup", "cpu", "large", "topology", "overrides")
MEASURES = ("median_us", "min_us", "max_us", "wall_us", "peak_host_bytes", "live_pool_bytes", "requested_bytes")


def load(prefix, suffix):
  return json.loads(Path(f"{prefix}-{suffix}.json").read_text())


def compare(base, candidate, suite):
  before = load(base, suite)
  after = load(candidate, suite)
  settings = before["settings"]
  if settings != after["settings"] or before["results"].keys() != after["results"].keys():
    raise ValueError(f"Mismatched cases or settings in {suite}")

  for key, original in before["results"].items():
    changed = after["results"][key]
    if original["check"] != changed["check"]:
      raise ValueError(f"Different results for {suite}/{key}")
    name, size, worlds, operation = key.split("/")
    result = {
      "suite": suite,
      "device": settings["device"],
      "case": name,
      "size": size,
      "worlds": worlds,
      "operation": operation,
      "repeats": settings["repeats"],
      "batch": settings["steps"] if "wall_us" in original else 1,
      "speedup": round(original["median_us"] / changed["median_us"], 5),
    }
    for measure in MEASURES:
      for label, data in (("base", original), ("candidate", changed)):
        value = data.get(measure)
        result[f"{label}_{measure}"] = round(value, 6) if isinstance(value, float) else value
    result["check"] = original["check"]
    yield result


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("base", help="Path prefix for baseline JSON files")
  parser.add_argument("candidate", help="Path prefix for candidate JSON files")
  parser.add_argument("--suite", choices=SUITES, action="append")
  args = parser.parse_args()
  rows = [r for suite in args.suite or SUITES for r in compare(args.base, args.candidate, suite)]
  writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
  writer.writeheader()
  writer.writerows(rows)


if __name__ == "__main__":
  main()
