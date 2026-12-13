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

"""Three-bin sums for deterministic float reductions without scatter records.

Keep 64-bit signed digits so even a full int32 row count cannot overflow an
individual bin. The final conversion to float happens once per output entry.
"""

import warp as wp


# A float occupies at most three adjacent base-8192 bins. This matches the
# width and depth of Warp's deterministic float scatter reduction on CUDA.
@wp.func_native(
  snippet="""
  if (value == 0.0f) return wp::vec4l();
  union { float f; int i; } special;
  if (!wp::isfinite(value)) {
    special.f = value;
    return wp::vec4l(-1, special.i, 0, 0);
  }
  // Scale the significand to an integer whose leading bit is in the first
  // 13-bit bin. Round each digit away from zero on a tie, preserving the
  // signed residual for the next digit.
  union { float f; unsigned int u; } x;
  x.f = value;
  int exponent = (x.u >> 23) & 255;
  if (!exponent) {
    x.f *= 16777216.0f;  // normalize subnormal input
    exponent = static_cast<int>((x.u >> 23) & 255) - 24;
  }
  int index = (254 - exponent) / 13;
  long long scaled = (x.u & 0x7fffff) | 0x800000;
  scaled <<= 14 - (254 - exponent) % 13;
  if (value < 0.0f) scaled = -scaled;
  int hi = static_cast<int>((scaled + (scaled < 0 ? -33554432 : 33554432)) / 67108864);
  int rem = static_cast<int>(scaled - hi * 67108864ll);
  int mid = (rem + (rem < 0 ? -4096 : 4096)) / 8192;
  int lo = rem - mid * 8192;

  return wp::vec4l(index + 1, hi, mid, lo);
"""
)
def _encode(value: float) -> wp.vec4l: ...


@wp.func_native(
  snippet="""
  if (a[0] == 0) return b;
  if (b[0] == 0) return a;
  // Keep the larger magnitude in a. Special values have the smallest index.
  if (a[0] > b[0]) {
    wp::vec4l tmp = b;
    b = a;
    a = tmp;
  }
  if (a[0] < 0) {
    if (b[0] >= 0) return a;
    union { float f; int i; } x, y;
    x.i = static_cast<int>(a[1]);
    y.i = static_cast<int>(b[1]);
    x.f += y.f;
    return wp::vec4l(-1, x.i, 0, 0);
  }
  // Discard only digits below the three retained bins.
  int shift = static_cast<int>(b[0] - a[0]);
  if (shift == 0) {
    a[1] += b[1];
    a[2] += b[2];
    a[3] += b[3];
  } else if (shift == 1) {
    a[2] += b[1];
    a[3] += b[2];
  } else if (shift == 2) {
    a[3] += b[1];
  }
  return a;
"""
)
def bin_merge(a: wp.vec4l, b: wp.vec4l) -> wp.vec4l: ...


@wp.func
def bin_add(bins: wp.vec4l, value: float) -> wp.vec4l:
  return bin_merge(bins, _encode(value))


@wp.func_native(
  snippet="""
  if (!bins[0]) return 0.0f;
  if (bins[0] < 0) {
    union { float f; int i; } special;
    special.i = static_cast<int>(bins[1]);
    return special.f;
  }
  double n = (bins[1] * 8192.0 + bins[2]) * 8192.0 + bins[3];
  // The low digit has weight 2^(90 - 13*index). Its exponent is always
  // normal in binary64. Warp 1.15's CPU runtime has no ldexp.
  union { double f; unsigned long long u; } scale;
  scale.u = static_cast<unsigned long long>(1023 + 90 - 13 * (bins[0] - 1)) << 52;
  return static_cast<float>(n * scale.f);
"""
)
def bin_value(bins: wp.vec4l) -> float: ...


# Finite float32 inputs use one-based leading bin indices from 1 to 22.
EMPTY_SCALE = 32


@wp.func
def bin_index(value: float) -> int:
  """Return the leading bin of a nonzero contribution (-1 for nonfinite inputs)."""
  return int(bin_add(wp.vec4l(), value)[0])


@wp.func
def add_scaled(total: wp.array[wp.int64], slot: int, scale: int, value: float):
  """Accumulate a nonzero value using the smallest bin index across all contributors.

  Each aligned term has magnitude below 2^38. Callers limit the number of
  contributions per output to at most 2^25 so the signed sum cannot overflow.
  """
  if scale < 0:
    if not wp.isfinite(value):
      # NaN or opposite infinities set both bits.
      flags = 3 if wp.isnan(value) else (1 if value > 0.0 else 2)
      wp.atomic_or(total, slot, wp.int64(flags))  # kernel_analyzer: ignore[atomic]
    return

  digits = bin_add(wp.vec4l(), value)
  shift = int(digits[0]) - scale
  if shift < 3:
    n = digits[1]
    if shift < 2:
      n = n * wp.int64(8192) + digits[2]
    if shift < 1:
      n = n * wp.int64(8192) + digits[3]
    wp.atomic_add(total, slot, n)  # kernel_analyzer: ignore[atomic]


@wp.func
def scaled_value(scale: int, total: wp.int64) -> float:
  """Decode a scaled integer reduction, including empty and nonfinite sums."""
  if scale == wp.static(EMPTY_SCALE):
    return 0.0
  if scale < 0:
    return wp.nan if total == wp.int64(3) else (wp.inf if total == wp.int64(1) else -wp.inf)
  return bin_value(wp.vec4l(wp.int64(scale), wp.int64(0), wp.int64(0), total))
