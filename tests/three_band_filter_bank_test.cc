// Compares ThreeBandFilterBank with a direct implementation of the filter bank
// that computes one output sample at a time from the full input history. The
// results have to be bit-exact, unless the compiler may use fused multiply-add
// instructions.

#include "modules/audio_processing/three_band_filter_bank.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace {

using webrtc::ThreeBandFilterBank;

constexpr int kNumBands = ThreeBandFilterBank::kNumBands;
constexpr int kBandSize = ThreeBandFilterBank::kSplitBandSize;
constexpr int kFrameSize = ThreeBandFilterBank::kFullBandSize;
constexpr int kNumFrames = 50;

// The polyphase filters. Filter `phase` + 3 * `shift` is used for the samples
// 3 * n + 2 - `phase` and is delayed by `shift` samples of a band. Filters 3
// and 9 are zero.
constexpr float kFilters[12][4] = {
    {-0.00047749f, -0.00496888f, +0.16547118f, +0.00425496f},
    {-0.00173287f, -0.01585778f, +0.14989004f, +0.00994113f},
    {-0.00304815f, -0.02536082f, +0.12154542f, +0.01157993f},
    {},
    {-0.00346946f, -0.02587886f, +0.04760441f, +0.00607594f},
    {-0.00154717f, -0.01136076f, +0.01387458f, +0.00186353f},
    {+0.00186353f, +0.01387458f, -0.01136076f, -0.00154717f},
    {+0.00607594f, +0.04760441f, -0.02587886f, -0.00346946f},
    {+0.00983212f, +0.08543175f, -0.02982767f, -0.00383509f},
    {},
    {+0.00994113f, +0.14989004f, -0.01585778f, -0.00173287f},
    {+0.00425496f, +0.16547118f, -0.00496888f, -0.00047749f}};

// The cosine modulation of each filter for the three bands.
constexpr float kRoot3 = 1.73205077f;
constexpr float kModulation[12][kNumBands] = {
    {2.f, 2.f, 2.f},    {kRoot3, 0.f, -kRoot3},
    {1.f, -2.f, 1.f},   {},
    {-1.f, 2.f, -1.f},  {-kRoot3, 0.f, kRoot3},
    {-2.f, -2.f, -2.f}, {-kRoot3, 0.f, kRoot3},
    {-1.f, 2.f, -1.f},  {},
    {1.f, -2.f, 1.f},   {kRoot3, 0.f, -kRoot3}};

using Signal = std::vector<float>;

float At(const Signal& signal, int n) {
  return n < 0 ? 0.f : signal[n];
}

float Filter(const Signal& in, int filter, int n) {
  const int shift = filter / 3;
  float sum = 0.f;
  for (int i = 0; i < 4; ++i) {
    sum = sum + At(in, n - shift - 4 * i) * kFilters[filter][i];
  }
  return sum;
}

std::array<Signal, kNumBands> ExpectedAnalysis(const Signal& in) {
  const int size = static_cast<int>(in.size()) / 3;
  std::array<Signal, kNumBands> out;
  out.fill(Signal(size, 0.f));
  for (int phase = 0; phase < 3; ++phase) {
    Signal subsampled(size);
    for (int n = 0; n < size; ++n) {
      subsampled[n] = in[3 * n + 2 - phase];
    }
    for (int filter = phase; filter < 12; filter += 3) {
      if (filter == 3 || filter == 9) {
        continue;
      }
      for (int n = 0; n < size; ++n) {
        const float filtered = Filter(subsampled, filter, n);
        for (int band = 0; band < kNumBands; ++band) {
          out[band][n] += kModulation[filter][band] * filtered;
        }
      }
    }
  }
  return out;
}

Signal ExpectedSynthesis(const std::array<Signal, kNumBands>& in) {
  const int size = static_cast<int>(in[0].size());
  Signal out(3 * size, 0.f);
  for (int filter = 0; filter < 12; ++filter) {
    if (filter == 3 || filter == 9) {
      continue;
    }
    Signal modulated(size, 0.f);
    for (int n = 0; n < size; ++n) {
      for (int band = 0; band < kNumBands; ++band) {
        modulated[n] += kModulation[filter][band] * in[band][n];
      }
    }
    for (int n = 0; n < size; ++n) {
      out[3 * n + filter % 3] += 3.f * Filter(modulated, filter, n);
    }
  }
  return out;
}

bool Matches(const char* name, const Signal& signal, const Signal& expected) {
#if defined(FP_FAST_FMAF)
  constexpr float kTolerance = 0.05f;
#else
  constexpr float kTolerance = 0.f;
#endif
  float max_diff = 0.f;
  for (size_t i = 0; i < expected.size(); ++i) {
    const float diff = std::fabs(signal[i] - expected[i]);
    // Also catches NaN.
    if (!(diff <= max_diff)) {
      max_diff = diff;
    }
  }
  const bool ok = max_diff <= kTolerance;
  printf("%s: %s, max difference %g\n", ok ? "ok" : "FAILED", name, max_diff);
  return ok;
}

}  // namespace

int main() {
  std::mt19937 random(1);
  std::uniform_real_distribution<float> uniform(-32768.f, 32767.f);

  Signal full_band(kNumFrames * kFrameSize);
  for (float& v : full_band) {
    v = uniform(random);
  }
  std::array<Signal, kNumBands> bands;
  // The old content of the output buffers must not matter.
  bands.fill(Signal(kNumFrames * kBandSize, 1000.f));
  ThreeBandFilterBank analysis_bank;
  for (int frame = 0; frame < kNumFrames; ++frame) {
    std::array<rtc::ArrayView<float>, kNumBands> out;
    for (int band = 0; band < kNumBands; ++band) {
      out[band] =
          rtc::ArrayView<float>(&bands[band][frame * kBandSize], kBandSize);
    }
    analysis_bank.Analysis(rtc::ArrayView<const float, kFrameSize>(
                               &full_band[frame * kFrameSize], kFrameSize),
                           out);
  }
  const std::array<Signal, kNumBands> expected_bands =
      ExpectedAnalysis(full_band);
  bool ok = true;
  for (int band = 0; band < kNumBands; ++band) {
    ok &= Matches("analysis", bands[band], expected_bands[band]);
  }

  // Use independent noise in the bands for the synthesis.
  for (Signal& band : bands) {
    for (float& v : band) {
      v = uniform(random);
    }
  }
  Signal synthesized(kNumFrames * kFrameSize, 1000.f);
  ThreeBandFilterBank synthesis_bank;
  for (int frame = 0; frame < kNumFrames; ++frame) {
    std::array<rtc::ArrayView<float>, kNumBands> in;
    for (int band = 0; band < kNumBands; ++band) {
      in[band] =
          rtc::ArrayView<float>(&bands[band][frame * kBandSize], kBandSize);
    }
    synthesis_bank.Synthesis(
        in, rtc::ArrayView<float, kFrameSize>(&synthesized[frame * kFrameSize],
                                              kFrameSize));
  }
  ok &= Matches("synthesis", synthesized, ExpectedSynthesis(bands));
  return ok ? 0 : 1;
}
