# Large batches and shared actuator targets

The [original scaling report](SCALING.md) covers the pinned software, device and robot assets. These follow-up runs used the same RTX 5070 Ti with 16 GiB. All times are medians per simulation step for the entire batch unless a specific function is named. Warp pool measurements exclude the CUDA context, graphics and allocations outside that pool.

## Sparse constraint sorting

At **65,536 deterministic G1 worlds** the peak pool allocation dropped by **2.42 GiB**. The old copy gathered all worlds into temporary arrays. The new one reuses a pair of scratch arrays across groups of worlds. The target is 64 MiB or enough to finish in 32 groups, whichever is larger. Consecutive lanes copy entries of the same row. The launch sizes stay fixed during graph replay.

[Seven comparisons](sort_memory.csv) isolate the change from [1fd315c6](https://github.com/JeelChatrola/mujoco_warp/tree/1fd315c68dd0e86454ec7f1dcb8f1d3c5f676529) to [5050df18](https://github.com/JeelChatrola/mujoco_warp/tree/5050df183032f38c8cc66b03cf5a797f27cfabd9). Each used seven samples. All input and trajectory hashes matched. The timing differences are small and sensitive to device clocks.

| Scene | Worlds | Previous peak MiB | New peak MiB | Previous ms | New ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| G1 | 512 | 94.8 | 91.7 | 0.569 | 0.563 |
| G1 | 8,192 | 1,188.5 | 925.2 | 4.604 | 4.529 |
| G1 | 32,768 | 4,688.5 | 3,451.2 | 19.825 | 19.618 |
| G1 | 65,536 | 9,355.1 | 6,880.6 | 40.958 | 40.166 |
| Hand | 8,192 | 1,766.9 | 1,766.9 | 3.349 | 3.348 |
| Humanoid | 16,384 | 793.2 | 775.7 | 2.541 | 2.535 |
| Three humanoids with external forces | 4,096 | 889.4 | 889.4 | 14.609 | 14.596 |

## Capacity on one GPU

[Four additional runs](capacity.json) tested the fork at `5050df18` alone. Each world starts from frame zero and uses the same G1 flat-ground control sequence. The comparisons above stop at 65,536 worlds. There is no upstream speedup estimate for the following runs.

| Worlds | Steps per trial | Trials | ms | Million world-steps/s | Peak pool GiB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 98,304 | 4 | 7 | 60.589 | 1.62 | 10.07 |
| 114,688 | 4 | 7 | 70.566 | 1.63 | 11.74 |
| 131,072 | 4 | 7 | 80.425 | 1.63 | 13.42 |
| 131,072 | 64 | 5 | 125.883 | 1.04 | 13.63 |

The longer run reached 2,359,296 simultaneous contacts across all worlds, 72 constraint rows per world and seven solver iterations. Its trajectory takes more work per step than the first four frames. Two untimed validation replays matched at every step in each configuration. No overflow flags were set. The largest run came close to exhausting the card. Leave room for other processes or reduce the world count.

## Two motors per joint or spatial tendon

[Thirty comparisons](drives.csv) use [upstream 666d4a34](https://github.com/google-deepmind/mujoco_warp/tree/666d4a34c67f603151f2251c5525e5a21c4f65e7) and the combined fork at `5050df18`. The models have independent slides, nonzero initial velocities and control, opposite gears, armature and damping, sparse CG, no collision and default nondeterministic execution. These are stress tests of repeated targets. See the original report for default-mode robot controls.

| Target | Targets per world | Worlds | Upstream ms | Fork ms | Step speedup | Upstream live MiB | Fork live MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Joint | 16 | 1,024 | 0.132 | 0.101 | 1.30× | 11.7 | 11.7 |
| Joint | 1,024 | 128 | 1.498 | 0.235 | 6.37× | 101.5 | 85.6 |
| Joint | 4,096 | 32 | 5.427 | 0.307 | 17.65× | 345.3 | 90.5 |
| Joint | 8,192 | 8 | 5.137 | 0.286 | 17.95× | 1,076.5 | 56.9 |
| Tendon | 16 | 1,024 | 0.155 | 0.134 | 1.15× | 13.1 | 13.1 |
| Tendon | 1,024 | 16 | 0.753 | 0.203 | 3.72× | 29.4 | 13.5 |
| Tendon | 4,096 | 4 | 2.541 | 0.351 | 7.23× | 274.0 | 19.2 |
| Tendon | 8,192 | 4 | 5.062 | 0.607 | 8.34× | 1,060.1 | 40.4 |

The actuator lists avoid scanning every motor for every target. At 8,192 joints, `passive` went from 1,579 to 10.6 µs and `crb` from 1,587 to 13.0 µs. At 8,192 tendons, `passive` went from 1,453 to 11.8 µs, while `crb` remained near 8.6 µs. The live pool sizes were sampled after upload, before state clones and capture. The combined comparison also includes earlier memory changes to model topology.

[The driver](measure_drives.py) captures each function separately. It times seven trials of twelve replays with CUDA events after warmup and a state reset. A separate validation run hashes the XML and initial state, then checks finite values, overflow and the selected output arrays across twelve launches. All 30 output digests matched between builds on this hardware. Nondeterministic execution can differ on other inputs or schedules.

## Follow-up on spatial tendon offsets

The [new run at bb005f78](https://github.com/JeelChatrola/mujoco_warp/tree/bb005f782d0e9dfef7c2a4f11efedc9baafe060b) uses the same upstream commit, models, controls and driver. On four worlds with 8,192 tendon targets each, the fork now takes **0.285 ms per step**. The [raw measurements](drives_wrap.csv) include all 30 comparisons. Every input and selected output digest matched upstream. The previous section records the earlier snapshot separately.

| Targets per world | Worlds | Upstream ms | Fork ms | Full-step speedup |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 1,024 | 0.154 | 0.128 | 1.21× |
| 128 | 256 | 0.329 | 0.201 | 1.64× |
| 1,024 | 16 | 0.765 | 0.140 | 5.46× |
| 4,096 | 4 | 2.499 | 0.197 | 12.72× |
| 8,192 | 4 | 5.032 | 0.285 | 17.64× |

Computing path addresses took 308 µs in a separate 592 µs profile of the 8,192-target step before the change. One thread walked all tendons in each world. In this benchmark every path contains only sites, so its offset and count already exist in the model. The same shortcut works with pulleys.

Mixed paths can have a different number of wrap points in each world. For these, the GPU uses one block per long row, or a global scan followed by subtracting each world's start for very long rows. The latter dispatch limits the extra offset array to 4 MiB and checks the range of 32-bit prefixes. Short rows and CPU execution retain the scalar scan. [Regression tests](../mujoco_warp/_src/smooth_test.py) cover both sides of the launch thresholds, fixed tendons, pulleys, a sphere and changing geometry. CUDA memcheck and initcheck reported zero errors on the eight selected wrap tests in both Warp 1.15 and 1.20.


## Reproduce

Run the setup and asset commands in [the original report](SCALING.md) through the command that downloads the G1 and hand assets. Keep `out` set and use a fresh process for each robot. The isolated comparison uses the two fork snapshots. The drive test uses upstream and the later snapshot.

```bash
mkdir -p "$out/before" "$out/after"
git archive 1fd315c68dd0e86454ec7f1dcb8f1d3c5f676529 | tar -x -C "$out/before"
git archive 5050df183032f38c8cc66b03cf5a797f27cfabd9 | tar -x -C "$out/after"
unset PYTHONPATH
uv run --no-sync python research/measure_drives.py "$out/base" "$out/after" > "$out/drives.csv"

mkdir -p "$out/wrap"
git archive bb005f782d0e9dfef7c2a4f11efedc9baafe060b | tar -x -C "$out/wrap"
uv run --no-sync python research/measure_drives.py "$out/base" "$out/wrap" > "$out/drives_wrap.csv"

for rev in before after; do
  export PYTHONPATH="$out/$rev"
  mkdir -p "$out/$rev-sort"
  for spec in g1:512 g1:8192 g1:32768 g1:65536 hand:8192 humanoid:16384 trio_force:4096; do
    IFS=: read -r scene worlds <<< "$spec"
    uv run --no-sync python research/measure_robots.py "$scene" "$worlds" \
      "$out/$rev-sort/$spec.json" --assets "$out/assets" --deterministic
  done
done
uv run --no-sync python research/compare_robots.py "$out/before-sort" "$out/after-sort"

# Optional high-memory runs on the later fork snapshot.
for worlds in 98304 114688 131072; do
  uv run --no-sync python research/measure_robots.py g1 "$worlds" \
    "$out/g1-$worlds.json" --assets "$out/assets" --deterministic
done
uv run --no-sync python research/measure_robots.py g1 131072 "$out/g1-long.json" \
  --assets "$out/assets" --deterministic --repeats 5 --steps 64
```
