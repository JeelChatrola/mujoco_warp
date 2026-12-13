# MuJoCo Warp scaling results

[Follow-up measurements](CAPACITY.md) cover shared actuator targets, sparse constraint sorting and deterministic batches up to 131,072 G1 worlds.

The largest robot gains were in deterministic simulation. On an RTX 5070 Ti, 512 Unitree G1s took **0.736 ms per step** instead of **121.31 ms** on the 64-step flat-ground replay. This includes all 512 worlds. All six 64-step deterministic workloads matched the upstream trajectory digest. Default-mode controls were within 2.1% of upstream in the separate short trials.

These results compare [upstream 666d4a34](https://github.com/google-deepmind/mujoco_warp/tree/666d4a34c67f603151f2251c5525e5a21c4f65e7) and [the combined implementation at 6e049b49](https://github.com/JeelChatrola/mujoco_warp/tree/6e049b49cde16e2ee64862bf5e84d41dcd8410ee). The [earlier report](../PERFORMANCE.md) covers adhesion and mesh/ray changes in isolation. The ratios in these reports overlap and should never be multiplied.

## Robot replays

The [64-step runs](robots64.csv) use five timed trials after warm-up. Both builds ran with `DeterminismType.ALL` (mask 7). The table reports median CUDA event time per batch step and peak used bytes in Warp's CUDA memory pool, in MiB.

| Scene | Worlds | Upstream ms | Fork ms | Speedup | Pool peak before → after |
|---|---:|---:|---:|---:|---:|
| Unitree G1 dance, start frame 0 | 512 | 121.308 | 0.736 | 164.7× | 3,673 → 96 |
| Unitree G1 dance, start frame 50 | 512 | 116.926 | 0.684 | 171.0× | 3,673 → 96 |
| G1 dance on a height field | 128 | 45.637 | 0.727 | 62.8× | 1,196 → 64 |
| Sharpa Wave grasp | 256 | 15.745 | 0.388 | 40.6× | 1,081 → 171 |
| Three humanoids with varying velocities and forces | 128 | 75.185 | 0.934 | 80.5× | 1,867 → 28 |
| Single humanoid | 1,024 | 1.481 | 0.328 | 4.5× | 110 → 50 |

The [short trials](robots.csv) use seven samples of four steps for G1 and eight for the other scenes. With identical models and default execution (mask 0), G1 took 0.301 → 0.298 ms, the humanoid took 0.191 → 0.188 ms and the three-humanoid scene took 0.268 → 0.262 ms. Those small differences are subject to timing noise. Default-mode floating-point reductions can run in different orders. We checked finite outputs and overflow flags there and kept the hashes for inspection. We require identical hashes only in deterministic mode.

The upstream deterministic path can record large numbers of individual scatter contributions. The fork visits relevant rows directly, uses ordered tree solves and accumulates some reductions into fixed-size integer bins. The speedups reflect how much of the original step went into these operations. A one-world three-humanoid case improved 2.2× versus 65.1× at 256 worlds in the short trials. On perturbed inputs the 256-world case improved 102.4×.

The benchmark captures one complete `mjw.step` after compilation. A separate untimed validation launches this graph and checks positions, velocities, accelerations, smooth acceleration, constraint and actuator forces, sensor values, contact and constraint counts, solver iterations and overflow flags after **every step**. Two independent deterministic replays must match byte for byte within each build. The comparison script also checks the input digest and matching output digests between builds. These checks cover the named arrays on these inputs, without proving bitwise equivalence for arbitrary scenes. In particular, subnormal reductions and some nearly coincident contact configurations can round differently.

Timed trials each reset the simulation and restore initial state before the first event. Control updates from `shuffle_dance.npz` and `grasp_mug.npz` are included in the timed window. Each trial synchronizes at the end. The three-humanoid perturbations use NumPy seed 2203. G1 uses 48 contacts and 192 constraint rows per world, the hand 48 and 160, the trio 100 and 192, and the humanoid 24 and 64. No buffer overflow was accepted.

Each case runs in a fresh process. The pool high-water mark includes setup, copied initial conditions, graph allocations and execution. It excludes the CUDA context, allocations outside that pool and idle reserved memory. The separate `capture_extra_bytes` column is the change in live pool usage across graph capture. Zero does not imply that execution uses no scratch space.

### Larger batches

[Capacity measurements](large_robots.json) ran only on the fork. They use the same short deterministic validation. Upstream memory use was already several GiB at 512 G1 worlds, so no extrapolated upstream speedup is given.

| Workload | Worlds | ms per step | Million world-steps/s | Peak pool MiB |
|---|---:|---:|---:|---:|
| G1 | 8,192 | 4.608 | 1.78 | 1,189 |
| G1 | 16,384 | 9.861 | 1.66 | 2,355 |
| G1 | 32,768 | 19.990 | 1.64 | 4,688 |
| G1 | 65,536 | 41.134 | 1.59 | 9,355 |
| Three humanoids | 8,192 | 22.650 | 0.36 | 1,779 |
| Perturbed three humanoids | 4,096 | 14.532 | 0.28 | 889 |
| Single humanoid | 16,384 | 2.516 | 6.51 | 793 |
| Sharpa Wave | 8,192 | 3.407 | 2.40 | 1,767 |

## Scaling and allocation tests

The [141 paired measurements](scaling.csv) include small controls and individual stages. These generated workloads intentionally stress one feature at a time. Full-step rows below use seven batches of 12 graph launches. Numbers are for a complete step across all worlds.

| Workload | Worlds | Upstream ms | Fork ms | Speedup |
|---|---:|---:|---:|---:|
| 16 free bodies with both touch and contact sensors | 1,024 | 0.358 | 0.220 | 1.6× |
| 4,096 free bodies with both sensors | 16 | 10.602 | 0.988 | 10.7× |
| Orthographic rangefinder over a 64 × 64 sphere grid | 4 | 12.870 | 0.294 | 43.8× |
| Perspective rangefinder over that grid | 4 | 12.863 | 0.318 | 40.5× |
| Rangefinder facing 4,096 overlapping boxes | 4 | 12.266 | 0.140 | 87.4× |
| 1920 × 1080 distance, normal and depth on a plane | 1 | 11.185 | 0.432 | 25.9× |
| 384 shared trunk bodies and 2,048 branches | 128 | 6.710 | 2.295 | 2.9× |

The sensor pass alone on 4,096 bodies took 9.15 ms upstream and 34 µs on the fork. The moving cameras use 127 × 95 rays except for the explicitly sized plane tests. These are range sensors, not rendered RGB frames. The 1080p camera eliminated 87 MiB of temporary `wp.empty` requests during graph capture. Requested bytes sum the instrumented calls and are separate from peak live memory.

Setup rows use seven synchronized calls after one warm-up. The host column is peak additional memory traced by Python `tracemalloc` during a separate call. It excludes native allocations that Python does not track. The GPU column is the net increase in live CUDA pool allocations on return. Both columns are in MiB. Verification reads optional fields after the timing and allocation snapshots.

| Operation | Upstream ms | Fork ms | Speedup | Host before → after | GPU before → after |
|---|---:|---:|---:|---:|---:|
| Upload 4,096 mutually eligible free spheres | 7,063.8 | 86.8 | 81.4× | 5,337 → 13.0 | 3,017 → 10.0 |
| Upload 4,096 bodies with two sensors each | 2,760.0 | 179.2 | 15.4× | 5,274 → 13.5 | 2,826 → 11.0 |
| Upload two opposite-order probes over 160 × 160 pairs | 2,824.4 | 36.3 | 77.8× | 9.35 → 6.26 | 1.65 → 1.45 |
| Create data for 2,048 free bodies | 254.2 | 6.67 | 38.1× | 338 → 0.74 | 4.41 → 4.41 |
| Upload 4,096 independent 8-DOF mass factors | 433.5 | 13.0 | 33.3× | 8,195 → 4.59 | 14.0 → 14.0 |
| Upload three-humanoid data for 2,048 worlds | 109.1 | 5.69 | 19.2× | 278 → 0.62 | 414 → 414 |

The smallest GPU pair-probe upload took 4.75 → 5.27 ms. Two additional 41-sample runs in opposite order gave 4.67 → 5.06 and 5.15 → 4.94 ms, so the small-case difference was inconsistent. Several small controls and branch velocity kernels were within 2% of upstream. The large-model gains come from avoiding dense pair and ancestry tables, reusing per-model data, and reading sparse factors directly.

### Compatibility and validation

- Some internal model arrays are now derived properties. Reading full `nxn_*` pair lists, `body_isdofancestor` or legacy `qLD_*` maps can allocate the requested dense data and may synchronize with the host. Code inspecting the dataclass fields directly should use the named properties. Normal sparse or sweep-based stepping does not need those expanded tables.
- For large meshes, `bvh_aabb` and `bvh_next` can be empty until a ray query needs them. Warm up ray queries before graph capture if the same model will be reused. On a first query inside capture the graph owns the temporary tables and rebuilds them on replay.
- The scaling script checked matching SHA-256 digests on selected model and state arrays in every row, including simulation steps 1, 4 and 12. It also compared stationary touch and contact sensor outputs with native MuJoCo. See the script for the exact fields.
- Full test runs at this revision passed on Warp 1.20.0 (5,460 GPU and 5,322 CPU tests) and 1.15.0 (5,360 GPU and 5,319 CPU tests). Skips were 43, 80, 48 and 83 respectively. Each run also reported 57 passing subtests. Warp 1.15 ran without OptiX.

## Reproduction

Measurements used Linux, Python 3.12.3, NumPy 2.3.4, MuJoCo core 4.1.1.dev1039187886, Warp 1.20.0, an AMD Ryzen 9 9900X, and an NVIDIA GeForce RTX 5070 Ti with driver 595.99.02. Run these commands from the fork root on Linux. Use a fresh output directory. The upstream setup cases can require over 8 GiB of extra host memory. The capacity suite needs at least 10 GiB of free pool space plus room for other GPU allocations.

```bash
uv sync --locked --all-extras
out=$(mktemp -d)
mkdir "$out/base" "$out/candidate"
git archive 666d4a34c67f603151f2251c5525e5a21c4f65e7 | tar -x -C "$out/base"
git archive 6e049b49cde16e2ee64862bf5e84d41dcd8410ee | tar -x -C "$out/candidate"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# Use the project's pinned asset manifests. Running one world also checks the data.
uv run --no-sync python benchmarks/run.py --nworld=1 --clear_warp_cache=false \
  --assets_root="$out/assets" -f '^(unitree_g1_flat|unitree_g1_hfield|sharpa_wave)$'

for rev in base candidate; do
  export PYTHONPATH="$out/$rev"
  for suite in short long; do
    uv run --no-sync python research/replay_suite.py "$suite" "$out/$rev-$suite" --assets "$out/assets"
  done
  for suite in steps stress topology setup large cpu overrides; do
    op=$suite
    device=cuda:0
    if [ "$suite" = cpu ]; then
      op=setup
      device=cpu
    fi
    uv run --no-sync python research/measure_scaling.py "$op" "$out/$rev-$suite.json" --device "$device"
  done
done
uv run --no-sync python research/compare_robots.py "$out/base-short" "$out/candidate-short"
uv run --no-sync python research/compare_robots.py "$out/base-long" "$out/candidate-long"
uv run --no-sync python research/compare_scaling.py "$out/base" "$out/candidate"
PYTHONPATH="$out/candidate" uv run --no-sync python research/replay_suite.py capacity \
  "$out/capacity" --assets "$out/assets"
```

For these measurements the host processes were pinned to logical CPU 6 for scaling and CPU 9 for the robot replays. The robot script reads the repository's humanoid files directly. The G1 and hand models use the assets selected in [unitree_g1](../benchmarks/unitree_g1/__init__.py) and [sharpa_wave](../benchmarks/sharpa_wave/__init__.py).
