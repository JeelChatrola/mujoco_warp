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
  if (value == 0.0f) return bins;
  if (bins[0] < 0 || !wp::isfinite(value)) {
    // Keep NaN and either sign of infinity out of the float-to-integer conversion.
    union { float f; int i; } special;
    special.i = bins[0] < 0 ? static_cast<int>(bins[1]) : 0;
    special.f += value;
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

  // Align both terms to the larger magnitude and discard digits outside
  // the three retained bins. The first component is one-based (0 = empty).
  int prev = bins[0] ? static_cast<int>(bins[0] - 1) : index;
  int shift = index - prev;
  if (shift > 0) {
    if (shift > 2) return bins;
    lo = (shift == 1 ? mid : hi);
    mid = (shift == 1 ? hi : 0);
    hi = 0;
    index = prev;
  }
  if (shift < 0) {
    bins[3] = shift == -1 ? bins[2] : (shift == -2 ? bins[1] : 0);
    bins[2] = shift == -1 ? bins[1] : 0;
    bins[1] = 0;
  }
  return wp::vec4l(index + 1, bins[1] + hi, bins[2] + mid, bins[3] + lo);
"""
)
def bin_add(bins: wp.vec4l, value: float) -> wp.vec4l: ...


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
