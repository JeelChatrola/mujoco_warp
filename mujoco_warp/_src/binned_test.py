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

"""Tests for deterministic float reductions."""

import numpy as np
import warp as wp
from absl.testing import absltest

from mujoco_warp._src import binned
from mujoco_warp._src.binned import bin_add
from mujoco_warp._src.binned import bin_value


@wp.kernel(module="unique", enable_backward=False)
def _sum_rows(values_in: wp.array2d[float], result_out: wp.array[float]):
  row = wp.tid()
  bins = wp.vec4l()
  for col in range(values_in.shape[1]):
    bins = bin_add(bins, values_in[row, col])
  result_out[row] = bin_value(bins)


@wp.kernel(module="unique", enable_backward=False)
def _scaled_rows(values_in: wp.array2d[float], total_out: wp.array2d[wp.int64], result_out: wp.array[float]):
  row = wp.tid()
  scale = int(binned.EMPTY_SCALE)
  for col in range(values_in.shape[1]):
    value = values_in[row, col]
    if value != 0.0:
      scale = wp.min(scale, binned.bin_index(value))
  for col in range(values_in.shape[1]):
    value = values_in[row, col]
    if value != 0.0:
      binned.add_scaled(total_out[row], 0, scale, value)
  result_out[row] = binned.scaled_value(scale, total_out[row, 0])


def _sum(values: np.ndarray) -> np.ndarray:
  result = wp.full(len(values), wp.inf, dtype=float)
  inputs = wp.array(values)
  wp.launch(_sum_rows, dim=len(values), inputs=[inputs], outputs=[result])
  scaled = wp.full(len(values), wp.inf, dtype=float)
  total = wp.zeros((len(values), 1), dtype=wp.int64)
  wp.launch(_scaled_rows, dim=len(values), inputs=[inputs], outputs=[total, scaled])
  np.testing.assert_array_equal(scaled.numpy(), result.numpy())
  return result.numpy()


class BinnedTest(absltest.TestCase):
  def test_large_sum(self):
    """A single digit can exceed int32 even with fewer than a million terms."""
    values = np.full((1, 600000), 2047.0, dtype=np.float32)
    np.testing.assert_array_equal(_sum(values), np.sum(values, axis=1, dtype=np.float64).astype(np.float32))

  def test_special_values(self):
    values = np.array(
      [[0, 0], [0.5, np.inf], [-np.inf, 2.0], [np.nan, 3.0], [np.inf, -np.inf], [1e30, -1e30]],
      dtype=np.float32,
    )
    np.testing.assert_array_equal(_sum(values), [0.0, np.inf, -np.inf, np.nan, np.nan, 0.0])

  @absltest.skipIf(not wp.get_device().is_cuda, "CUDA uses binned float scatter sums.")
  def test_scatter_rounding(self):
    """Accumulate values with widely varying magnitudes, including exact cancellations."""

    @wp.kernel(module="unique", module_options={"enable_backward": False, "deterministic": wp.DeterministicMode.RUN_TO_RUN})
    def scatter(values_in: wp.array2d[float], result_out: wp.array[float]):
      row, col = wp.tid()
      wp.atomic_add(result_out, row, values_in[row, col])

    rng = np.random.default_rng(73)
    values = np.ldexp(rng.standard_normal((257, 64)), rng.integers(-40, 30, size=(257, 64))).astype(np.float32)
    values[::2, 1::4] = -values[::2, ::4]
    ref = wp.zeros(len(values), dtype=float)
    wp.launch(scatter, dim=values.shape, inputs=[wp.array(values)], outputs=[ref])
    np.testing.assert_array_equal(_sum(values), ref.numpy())
    np.testing.assert_array_equal(_sum(values[:, ::-1].copy()), ref.numpy())


if __name__ == "__main__":
  wp.init()
  absltest.main()
