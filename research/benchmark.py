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

"""Compare this checkout with the upstream commit. Run from the repository root."""

import argparse
import json
import os
import statistics
import subprocess
import sys
import tarfile
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scenes import CASES
from scenes import get_case
from scenes import scene_path

BASE = "666d4a34c67f603151f2251c5525e5a21c4f65e7"
ORDER = ("base1", "patch1", "patch2", "base2")


def _source(dest, commit):
  dest.mkdir()
  archive = dest / "source.tar"
  subprocess.run(["git", "archive", f"--output={archive}", commit, "mujoco_warp"], check=True)
  with tarfile.open(archive) as tree:
    tree.extractall(dest, filter="data")
  return dest


def _diff(a, b):
  """Report all unequal fields, not just the largest position difference."""
  errors = {}
  with np.load(a) as old, np.load(b) as new:
    if set(old.files) != set(new.files):
      raise ValueError(f"Different fields in {a} and {b}")
    count = len(old.files)
    for field in sorted(old.files):
      x, y = old[field], new[field]
      if x.shape != y.shape:
        raise ValueError(f"{field} changed shape from {x.shape} to {y.shape}")
      if not np.array_equal(x, y):
        errors[field] = float(np.max(np.abs(x.astype(np.float64) - y)))
  return count, errors


def _official(source, out, cases):
  """Run the repository's own benchmark tool with the same capacities and no control noise."""
  env = dict(os.environ, PYTHONPATH=str(source))
  stats = {}
  for name, case in cases.items():
    if case.readback:
      continue
    cmd = [
      str(Path(sys.executable).parent / "mjwarp-testspeed"),
      str(scene_path(name, out)),
      f"--nworld={case.worlds}",
      f"--nconmax={case.nconmax}",
      f"--njmax={case.njmax}",
      f"--nstep={case.steps}",
      "--noise_std=0",
      "--overflow_behavior=error",
      "--format=json",
    ]
    output = subprocess.check_output(cmd, env=env, text=True)
    metrics = json.loads(next(line for line in reversed(output.splitlines()) if line.startswith("{")))
    if metrics["converged_worlds"] != case.worlds:
      raise RuntimeError(f"Unconverged simulation for {name}")
    stats[name] = {k: metrics[k] for k in ("steps_per_second", "converged_worlds", "model_memory", "data_memory")}
    print(f"{name:18} {metrics['steps_per_second']:12,.0f} world steps/s", flush=True)
  return stats


def _summarize(out, name, case):
  paths = [out / tag for tag in ORDER]
  results = [json.loads((path / f"{name}.json").read_text()) for path in paths]
  states = [path / f"{name}.npz" for path in paths]
  # Compare both validation runs of each revision. A single pair can hide a divergent world.
  diff = {}
  for i in (0, 3):
    for j in (1, 2):
      count, errors = _diff(states[i], states[j])
      for field, error in errors.items():
        diff[field] = max(error, diff.get(field, 0.0))
  mismatches = []
  for step, counts in enumerate(zip(*(r["contacts"] for r in results), strict=True), start=1):
    if len(set(counts)) > 1:
      mismatches.append({"step": step, **dict(zip(ORDER, counts, strict=True))})
  if case.readback and diff:
    raise RuntimeError(f"Readback mismatch in {name}: {diff}")
  record = {
    "case": asdict(case),
    "fields_checked": count,
    "max_abs_error": diff,
    "base_repeat_error": _diff(states[0], states[3])[1],
    "patch_repeat_error": _diff(states[1], states[2])[1],
    "contacts_equal": not mismatches,
    "contact_mismatches": mismatches,
    "contact_range": [min(results[0]["contacts"]), max(results[0]["contacts"])],
  }
  for label, i, j in (("base", 0, 3), ("patch", 1, 2)):
    times = results[i]["ms"] + results[j]["ms"]
    record[label + "_ms"] = times
    record[label + "_median_ms"] = statistics.median(times)
    if "wall_ms" in results[i]:
      wall = results[i]["wall_ms"] + results[j]["wall_ms"]
      record[label + "_wall_ms"] = wall
      record[label + "_wall_median_ms"] = statistics.median(wall)
  record["speedup"] = record["base_median_ms"] / record["patch_median_ms"]
  print(f"{name:18} {record['speedup']:8.2f}x, {len(diff)}/{count} final fields differ")
  return record


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("output", type=Path, help="directory for timings, generated scenes and output arrays")
  parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
  parser.add_argument("--samples", type=int, default=5, help="samples per pass, two passes per revision")
  parser.add_argument("--steps", type=int, help="override the number of simulation steps in every sample")
  parser.add_argument("--candidate", help="time a package from another Git revision, leaving the checkout unchanged")
  parser.add_argument("--official", action="store_true", help="also measure simulation with mjwarp-testspeed")
  parser.add_argument("--verify", action="store_true", help="also compare rays, deterministic rollouts and convex hulls")
  parser.add_argument("--verify-only", action="store_true", help="run the extra checks without timing")
  args = parser.parse_args()
  if args.samples < 1:
    parser.error("samples must be positive")
  if args.steps is not None and args.steps < 1:
    parser.error("steps must be positive")
  cases = {name: get_case(name, args.steps) for name in args.cases}
  out = args.output.resolve()
  out.mkdir(parents=True, exist_ok=True)
  ref = args.candidate or "HEAD"
  commit = subprocess.check_output(["git", "rev-parse", "--verify", "--end-of-options", ref + "^{commit}"], text=True).strip()
  revision = subprocess.check_output(["git", "rev-parse", f"{commit}:mujoco_warp"], text=True).strip()
  dirty = not args.candidate and bool(subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "mujoco_warp"]).returncode)
  with tempfile.TemporaryDirectory() as tmp:
    patch = _source(Path(tmp) / "patch", commit) if args.candidate else Path.cwd()
    roots = {"base": _source(Path(tmp) / "base", BASE), "patch": patch}
    if args.verify or args.verify_only:
      for label, source in roots.items():
        cmd = [sys.executable, "research/checks.py", str(source), str(out)]
        if label == "base":
          cmd.append("--baseline")
        print(f"Checking {label}", flush=True)
        subprocess.run(cmd, env=dict(os.environ, PYTHONPATH=str(source)), check=True)
      if args.verify_only:
        return
    for tag in ORDER:
      source = roots[tag[:-1]]
      env = dict(os.environ, PYTHONPATH=str(source))
      cmd = [sys.executable, "research/measure.py", str(source), str(out / tag), str(args.samples), *args.cases]
      if args.steps is not None:
        cmd.extend(("--steps", str(args.steps)))
      subprocess.run(cmd, env=env, check=True)
    device = json.loads((out / "base1/device.json").read_text())
    results = {name: _summarize(out, name, case) for name, case in cases.items()}
    report = dict(base_commit=BASE, patch_package_tree=revision, dirty=dirty, environment=device, cases=results)
    if args.candidate:
      report["candidate_commit"] = commit
    if args.official:
      report["testspeed"] = {label: _official(src, out, cases) for label, src in roots.items()}
    (out / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(out / "results.json")


if __name__ == "__main__":
  main()
