# MuJoCo Warp performance and correctness

[The extended scaling report](research/SCALING.md) covers deterministic robot replays, larger batches, setup memory and the current compatibility notes.

The largest gain without a camera came from an adhesion kernel. It scheduled work for every combination of actuator, contact slot and degree of freedom, even when a contact could only affect one actuator and six columns. On an RTX 5070 Ti, the generated 256-pad stress test went from **11.835 to 0.207 ms** per step across eight worlds (57.2×). The 32-world shared gripper measured 11.6×. Both cases time the whole physics step.

The gains depend on what dominates the step. The four unmodified control scenes in the first table measured between 0.99× and 1.00×. These benchmarks do not establish a general speedup for locomotion, rendering or arbitrary models.

[Upstream baseline](https://github.com/google-deepmind/mujoco_warp/commit/666d4a34c67f603151f2251c5525e5a21c4f65e7) · [Measured package](https://github.com/JeelChatrola/mujoco_warp/tree/7e0b012fbdec2602b73c7e33ba55351186855067/mujoco_warp) · [Raw samples](research/results.json) · [Correctness results](research/checks.json)

## Full simulation steps

Times are median GPU milliseconds for one complete `mjw.step` **across the whole batch**. Each sample is a rollout average. The last column gives the throughput ratio from the repository's separate `mjwarp-testspeed` command, which synchronizes after each step. All worlds passed its final position check and no buffer overflow was reported.

| Scene | Worlds | Steps per sample | Upstream ms | Fork ms | Speedup | CLI speedup |
|---|---:|---:|---:|---:|---:|---:|
| 128 independent adhesion pads | 32 | 32 | 6.081 | 0.246 | 24.70× | 21.49× |
| 256 independent adhesion pads | 8 | 32 | 11.835 | 0.207 | 57.24× | 48.61× |
| 256 pads on a shared gripper | 32 | 32 | 8.124 | 0.700 | 11.61× | 11.14× |
| Torus SDF against the Spot mesh | 16 | 12 | 76.196 | 2.062 | 36.95× | 33.52× |
| Mug with a depth sensor | 16 | 12 | 79.529 | 0.327 | 243.35× | 217.71× |
| Height field with a depth sensor | 16 | 12 | 55.758 | 0.201 | 278.05× | 210.64× |
| ALOHA with a depth sensor | 16 | 12 | 10.176 | 2.037 | 5.00× | 4.79× |
| Stock single-actuator adhesion | 4,096 | 64 | 0.144 | 0.145 | 0.99× | 1.00× |
| Stock humanoid | 4,096 | 64 | 0.439 | 0.440 | 1.00× | 1.00× |
| Stock mug | 16 | 64 | 0.095 | 0.096 | 1.00× | 1.00× |
| Stock ALOHA | 16 | 64 | 0.280 | 0.279 | 1.00× | 1.00× |

For 256 independent pads, the shared gripper and the torus, synchronized wall times gave 57.18×, 11.61× and 36.94×. Even the fastest upstream sample divided by the slowest fork sample yielded 57.10×, 11.56× and 36.83×, respectively.

- **Adhesion** uses generated scenes with one actuator per sphere, a sparse Jacobian, an elliptic friction cone, a conjugate gradient solver and constant control of 0.2. Independent pads have free joints. The gripper connects vertical slides to a floating base. Both revisions use ten solver iterations at most for free pads. A gripper pilot reached that limit, so both revisions use a limit of 50 for the gripper at both rollout lengths. Total pad contact counts were constant during the 32-step validation runs.
- **Mesh contact** uses the shipped 5,856-triangle Spot asset and the torus signed distance field (SDF) plugin in a generated contact scene. Both versions use three SDF iterations and ten initial samples.
- **Depth** adds 64 × 48 camera rangefinders to the mug and ALOHA scenes. A third camera moves above a generated 256 × 256 height field. Each batch includes 49,152 rays. These measurements cover sensor data inside physics steps and exclude RGB rendering. In the final validation frame of the short runs, 6.8% of mug rays, 76.5% of height field rays and 54.7% of ALOHA rays returned positive depths. Scenes with few hits benefit particularly from rejecting empty space early.
- **Controls** load the unmodified single-actuator adhesion test, humanoid benchmark, mug and ALOHA pot test models. [Scene construction and buffer capacities](research/scenes.py) are shared between the two versions.

## Longer rollouts

Each [longer measurement](research/sustained.json) averages 128 consecutive steps. The table reports the median of six samples per revision, using the same models, capacities, solver limits and reset states as the first table. The last two columns show whether total contact counts matched at every validation step and the maximum absolute final `qpos` difference across every upstream and fork validation pair. Contact ranges cover the first upstream validation batch. A match in total counts alone cannot establish that every contact is identical. The torus separates from the mesh during this rollout.

| Scene | Upstream ms | Fork ms | Speedup | Contact range upstream | Counts agree | Max position difference |
|---|---:|---:|---:|---:|:---:|---:|
| 128 independent adhesion pads | 6.077 | 0.241 | 25.26× | 4,096 | Yes | 0 |
| 256 independent adhesion pads | 11.842 | 0.201 | 59.01× | 2,048 | Yes | 0 |
| 256 pads on a shared gripper | 8.283 | 0.858 | 9.65× | 7,872–8,192 | Yes | 2.24e-07 |
| Torus SDF against the Spot mesh | 66.636 | 1.873 | 35.57× | 0–48 | Yes | 8.49e-06 |
| Mug with a depth sensor | 79.486 | 0.327 | 243.31× | 0–48 | Yes | 7.24e-11 |
| Height field with a depth sensor | 62.222 | 0.206 | 302.27× | 0 | Yes | 0 |
| ALOHA with a depth sensor | 10.189 | 2.191 | 4.65× | 0–64 | Yes | 2.49e-09 |
| Stock single-actuator adhesion | 0.145 | 0.145 | 1.00× | 16,384 | Yes | 0 |
| Stock humanoid | 0.468 | 0.468 | 1.00× | 8,192–49,152 | Yes | 7.2e-06 |
| Stock mug | 0.095 | 0.095 | 1.00× | 0–48 | Yes | 7.15e-11 |
| Stock ALOHA | 0.287 | 0.287 | 1.00× | 0–64 | Yes | 2.6e-09 |

On the shared gripper the fork saved 7.42 ms per batch step over 32 steps and 7.43 ms over 128. The longer run fell below 10× as the solver took more time. In separate fork traces, the solver grew from about 0.45 to 0.61 ms per batch step, while actuator transmission stayed near 0.052 ms. The traces are diagnostic and excluded from the ratios.

## Copy one world to host memory

Each timing covers one synchronous `mjw.get_data_into` call selecting the last world. This operation is separate from stepping. All compared nonempty host fields matched exactly, including contacts and constraints. Unused arena capacity and inactive fields are excluded.

| Model | Worlds on GPU | Fields compared | Upstream ms | Fork ms | Speedup |
|---|---:|---:|---:|---:|---:|
| Humanoid | 1 | 107 | 1.661 | 1.687 | 0.98× |
| Humanoid | 8,192 | 107 | 22.318 | 1.770 | 12.61× |
| Three humanoids | 4,096 | 110 | 56.030 | 1.903 | 29.44× |

For the single-world control, the median rose by 0.026 ms. The savings come from avoiding transfers for other worlds.

## Individual performance fixes

Each [standalone test](research/isolated.json) compares one branch directly with upstream. It uses six samples per revision, the same settings as the first table and a fresh pair of upstream runs for each branch. The final column repeats the combined measurement for comparison. A dash means that branch was outside the scope of that test.

| Scene | Adhesion | Mesh traversal | Height field | Ray batching | Readback | Combined |
|---|---:|---:|---:|---:|---:|---:|
| 128 independent pads | 24.73× | — | — | — | — | 24.70× |
| 256 independent pads | 57.09× | — | — | — | — | 57.24× |
| Shared gripper | 11.74× | — | — | — | — | 11.61× |
| Stock single actuator | 1.00× | — | — | — | — | 0.99× |
| Torus contact | — | 36.21× | — | — | — | 36.95× |
| Mug depth | — | 95.21× | — | 12.15× | — | 243.35× |
| Terrain depth | — | — | 40.04× | 15.20× | — | 278.05× |
| ALOHA depth | — | 2.94× | — | 2.20× | — | 5.00× |
| Single-world readback | — | — | — | — | 1.00× | 0.98× |
| Read one of 8,192 | — | — | — | — | 13.22× | 12.61× |
| Read one of 4,096 | — | — | — | — | 28.82× | 29.44× |

## Changes in this fork

Each link compares an independent branch with the same upstream commit. The combined `research/evaluate` branch includes all the changes. Its gains depend on interactions between the fixes. The standalone ratios cannot be added or multiplied.

- [adhesion-contacts](https://github.com/JeelChatrola/mujoco_warp/compare/666d4a34c67f603151f2251c5525e5a21c4f65e7...e28c3fd9e5ef46fa96d0f7697f66966dbe31e5ab) looks up the actuators of the two contacting bodies, bounds sparse work by the maximum row width and packs nonzero columns in order. One thread handles rows of up to 64 values. Wider rows use a parallel scan on the GPU. The original accumulation launch for 256 independent pads scheduled 256 × 4,096 × 1,536 = 1,610,612,736 logical threads. The new accumulation launch schedules 4,096 × 2 × 6 = 49,152, using the two sides of each contact and the upper bound on nonzero columns. Other kernels still run each step. Gap contacts without a row still cover all DOFs. Deterministic accumulation retains full width.
- [mesh-ray-bvh](https://github.com/JeelChatrola/mujoco_warp/compare/666d4a34c67f603151f2251c5525e5a21c4f65e7...a973d08fccf456489ed9bed7ad267ba44aaf6edb) walks MuJoCo's existing mesh bounding volume hierarchies with precomputed escape links. It falls back to a face scan for absent trees, limits searches by earlier hits and shares a mesh ray between SDF distance and gradient calculations.
- [heightfield-rays](https://github.com/JeelChatrola/mujoco_warp/compare/666d4a34c67f603151f2251c5525e5a21c4f65e7...0b0082a32ac3c5c5cdbc43b58e427dd00d672172) visits only crossed cells with conservative bounds and resolves equal hits in the original grid order.
- [batched-rays](https://github.com/JeelChatrola/mujoco_warp/compare/666d4a34c67f603151f2251c5525e5a21c4f65e7...52bd92e8a3329338d369233840575850807e1c36) gives large batches one thread per ray, keeps small batches parallel within each ray and chooses the lowest geometry ID on ties. The crossover uses GPU multiprocessor count and scene size. Other hardware may have a different optimum.
- [world-readback](https://github.com/JeelChatrola/mujoco_warp/compare/666d4a34c67f603151f2251c5525e5a21c4f65e7...0bb15496af72d77fa4db8ff322fa1af0aeaeaddd) transfers the requested world's state and gathers its active contacts. It still reads active contact IDs and types for the batch. Negative indices now select matching state and contacts, with bounds checks.
- [epa-origin-edge](https://github.com/JeelChatrola/mujoco_warp/compare/666d4a34c67f603151f2251c5525e5a21c4f65e7...77bfa894df4bdab8727c204930b2a65d6f1cae08) repairs missing penetrations in convex collision detection. It retries a degenerate starting triangle from its edge at most once and protects nearly coplanar faces during expansion.
- [optix-lifetime](https://github.com/JeelChatrola/mujoco_warp/compare/666d4a34c67f603151f2251c5525e5a21c4f65e7...16003591d3909f4963a7d5b8336985eb4d3b499d) captures integer offsets instead of the render context and model in an OptiX kernel closure. With cyclic garbage collection paused, all eight dropped contexts remained alive upstream. The fork released all eight.
- [verify-adhesion](https://github.com/JeelChatrola/mujoco_warp/compare/666d4a34c67f603151f2251c5525e5a21c4f65e7...09650fcc55d838cdfb2b0d2b4162a2e8a143661b) runs the pull-off and tether checks directly when CUDA error checking is enabled. Warp disallows graph capture in that mode. The normal test still captures and replays a graph.
- [island-gradient-test](https://github.com/JeelChatrola/mujoco_warp/compare/666d4a34c67f603151f2251c5525e5a21c4f65e7...814824fd121abc619106ebba9674ec540ed9890a) prevents an intermittent overflow warning by computing the reference gradient only on initialized rows. In a diagnostic with extreme values in the 2,002 padding entries, the upstream test overflowed on CPU and GPU. The revised test checked all 206 active rows with the original tolerances on both devices.

**Memory tradeoff.** Mesh traversal adds approximately 28 bytes per static BVH node and four bytes per mesh, once per uploaded model. The CLI reports total model increases of 1.31 MiB for mug, 3.46 MiB for ALOHA and 5.64 MiB for the torus scene. Its reported data allocation was unchanged for every timed simulation. Model construction, device upload and compilation are outside the timing window.

## Correctness and limits

- The CUDA suite had **5,280 passes, 43 skips and 57 passing subtests**. All pre-commit hooks passed. With CUDA hidden, the CPU suite had **5,144 passes, 78 skips and 57 passing subtests**. With CUDA error checking enabled, 176 targeted tests passed and five were skipped. On Warp 1.15, a smaller selection of 33 tests passed on both CPU and CUDA.
- All 475,136 ray distances in the direct ray checks matched upstream bit for bit across the mug, ALOHA and six height fields. 2,134 rays selected a different geometry at an exactly tied distance. Isolating each competing geometry confirmed both hits. The lower ID rule changed one surface normal. Exhaustive mesh scans also matched the accelerated path, including IDs and normals.
- All three depth sensors had exactly matching final readings in the short validation runs. At 128 steps, the largest absolute difference was 5.96e-08. There were 16 differing values out of 49,152 in the mug frame. The other two depth frames matched exactly.
- Deterministic 128-step SDF runs with Spot and a die matched upstream and the fork's exhaustive triangle scan exactly across all ten recorded fields, including contact distances, points and frames. The two-world, 64-pad gripper matched upstream exactly across all seven recorded fields for 16 deterministic steps.
- An earlier mesh prototype changed contact counts for one world on five steps of a long rollout. Two positions at step 22 were sensitive to floating-point rounding. Keeping gradient descent in a separate GPU function fixed the observed difference. In a separate diagnostic replay of 26,728 saved poses, all 25,514 contacts matched upstream exactly. Additional runs of 64 batches of 16 worlds had no contact-count differences over 128 steps. The [replay check](research/checks.py) covers the two sensitive poses and their neighboring float32 values. All 11,178 contacts across 3,726 poses matched exactly. Warp 1.15 uses its default inlining behavior. The 3,726-pose replay also matched its upstream reference exactly on that version.
- For the first table, untimed validation runs had identical sequences of total contact counts across all four passes. The largest absolute final `qpos` difference across upstream and fork validation runs was 3.7e-06. Two upstream validation runs differed by up to 3.01e-06. Parallel reductions and floating-point evaluation can change velocities, accelerations and forces. See the per-field differences in the JSON files before relying on exact trajectories.

### Convex contacts

The geometry check forms a convex hull of all pairwise vertex differences and compares each interior point's distance to the nearest hull plane with the deepest contact reported by the simulator. A miss means the reference penetrates beyond the threshold and Warp reports no negative distance. Repeated placements are included. The threshold is 1e-5 in model units, except for the last sweep at 1e-6.

| Input | Placements | Upstream misses | Fork misses | Changes closer to reference |
|---|---:|---:|---:|---:|
| Identical wedges | 32,768 | 6,624 | 0 | 6,624 of 6,624 |
| Aligned mesh boxes | 3,458 | 416 | 0 | 416 of 416 |
| Eight shape pairs | 81,920 | 100 | 0 | 420 of 420 |
| More angles and offsets | 262,144 | 398 | 0 | 1,155 of 1,155 |
| Within 1e-5 of the boundary | 262,144 | 1,443 | 4 | 1,444 of 1,444 |

No outside placement beyond the corresponding threshold produced a negative distance. The four misses in the last row remain a known limit. Even when overlap is recognized, reported contact depths can differ from the hull distance. In the two broad mixed sweeps, 4,828 and 18,071 interior placements still differed by more than 1e-5, respectively. The last column counts changes larger than 1e-6. The depth comparison uses a fixed 1e-5 tolerance in every sweep. These checks do not establish full contact-manifold equivalence.

## Reproduce

Measured on one NVIDIA GeForce RTX 5070 Ti (16 GB, driver 595.99.02) with a Ryzen 9 9900X, Python 3.12.3, Warp 1.20.0, warp-optix 0.3.0, mujoco-core 4.1.1.dev1039187886, NumPy 2.3.4 and SciPy 1.16.2. The measured package tree hash was `0069803109648c722bef5c27e4dcb20435c5713c`. The only subsequent package edit was in `island_solver_test.py`. All runtime files are identical to the measured tree.

Use a compatible CUDA device. The combined branch contains seven runtime changes, two test fixes and the comparison harness. The harness uses `git archive` to extract the baseline into a temporary directory, so the upstream commit must be available locally.

```bash
git clone --branch research/evaluate https://github.com/JeelChatrola/mujoco_warp.git
cd mujoco_warp
uv sync --locked --python 3.12 --all-extras
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --no-sync python -u research/benchmark.py /tmp/mjw-comparison --samples 7 --verify --official
uv run --no-sync python -u research/benchmark.py /tmp/mjw-long --samples 3 --steps 128 \
  --cases independent-128 independent-256 gripper-256 torus mug-depth terrain-depth aloha-depth adhesion humanoid mug aloha
uv run --no-sync pre-commit run --all-files
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform uv run --no-sync pytest -n 8 -q --tb=short
CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu uv run --no-sync pytest -n 6 --cpu -q --tb=short
uv run --no-sync pytest --verify_cuda -q mujoco_warp/_src/{ray,smooth,collision_driver,io}_test.py \
  -k 'mesh or sdf or adhesion or heightfield or hfield or world_id or get_data_into or gap_contact or origin_edge'
```

[The driver](research/benchmark.py) uses fresh processes in upstream, fork, fork, upstream order. Each pass of the main comparison collects seven samples per scene for 14 samples per revision. The driver compares both upstream validation runs against both fork validation runs, records the largest difference in each final field and lists steps with differing contact counts. [The timing code](research/measure.py) captures one step as a CUDA graph, rehearses the full rollout while checking overflows and finite positions, resets before every sample and records CUDA events plus synchronized wall time. Readback timing starts after three warm-up calls. Each CLI ratio uses one additional run per version, with control noise disabled and errors on overflow. For a shorter run, use `--cases independent-256 torus` or run just [the correctness sweeps](research/checks.py) with `--verify-only`.

Reproduce the standalone timings by adding `--candidate` and a branch name or commit to the same command. For example, the following compares only the adhesion changes. The JSON records the resolved commit and package tree.

```bash
uv run --no-sync python -u research/benchmark.py /tmp/mjw-adhesion --samples 3 \
  --candidate origin/jeel/adhesion-contacts --cases independent-128 independent-256 gripper-256 adhesion
```
