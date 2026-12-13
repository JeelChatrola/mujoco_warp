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

"""Check paired replay runs and print timings and memory use as CSV."""

import argparse
import csv
import json
import sys
from pathlib import Path

KEY = ("scene", "worlds", "deterministic", "frame")
METRICS = (
  "median_us",
  "min_us",
  "max_us",
  "wall_us",
  "model_data_bytes",
  "capture_extra_bytes",
  "peak_pool_bytes",
  "max_contacts",
  "max_rows",
  "max_iterations",
)


def load(folder):
  runs = {}
  for file in folder.glob("*.json"):
    data = json.loads(file.read_text())
    key = tuple(data[k] for k in KEY)
    if key in runs:
      raise ValueError(f"Duplicate case {key} in {folder}")
    runs[key] = data
  if not runs:
    raise ValueError(f"No JSON runs found in {folder}")
  return runs


def compare(a, b):
  if a.keys() != b.keys():
    raise ValueError(f"Unpaired robot cases {a.keys() ^ b.keys()}")
  for key in sorted(a):
    base, candidate = a[key], b[key]
    for field in ("steps", "repeats", "inputs"):
      if base[field] != candidate[field]:
        raise ValueError(f"Different {field} for {key}")
    if base["deterministic"] and base["outputs"] != candidate["outputs"]:
      raise ValueError(f"Different deterministic trajectory for {key}")
    row = {k: base[k] for k in (*KEY, "steps", "repeats")}
    row["speedup"] = round(base["median_us"] / candidate["median_us"], 5)
    for metric in METRICS:
      for label, result in (("base", base), ("candidate", candidate)):
        value = result[metric]
        row[f"{label}_{metric}"] = round(value, 6) if isinstance(value, float) else value
    row["inputs"] = base["inputs"]
    row["base_outputs"] = base["outputs"]
    row["candidate_outputs"] = candidate["outputs"]
    yield row


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("base", type=Path)
  parser.add_argument("candidate", type=Path)
  args = parser.parse_args()
  rows = list(compare(load(args.base), load(args.candidate)))
  writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
  writer.writeheader()
  writer.writerows(rows)


if __name__ == "__main__":
  main()
