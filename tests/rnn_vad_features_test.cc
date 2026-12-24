// Compares feature extraction functions of the RNN VAD with straightforward
// versions of the same computation. The results have to be bit-exact, unless
// the compiler may use fused multiply-add instructions.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "modules/audio_processing/agc2/rnn_vad/common.h"
#include "modules/audio_processing/agc2/rnn_vad/lp_residual.h"
#include "modules/audio_processing/agc2/rnn_vad/spectral_features_internal.h"

namespace {

using webrtc::rnn_vad::kFrameSize20ms24kHz;
using webrtc::rnn_vad::kNumLpcCoefficients;
using webrtc::rnn_vad::kOpusBands24kHz;

constexpr int kNumBins = kFrameSize20ms24kHz / 2;

template <size_t N>
bool Matches(const std::array<float, N>& a, const std::array<float, N>& b) {
#if defined(FP_FAST_FMAF)
  for (size_t i = 0; i < N; ++i) {
    if (std::fabs(a[i] - b[i]) > 1e-3f * (1.f + std::fabs(b[i]))) {
      return false;
    }
  }
  return true;
#else
  return std::memcmp(a.data(), b.data(), sizeof(a)) == 0;
#endif
}

// Computes the LPC coefficients with one sum at a time.
std::array<float, kNumLpcCoefficients> ExpectedLpcCoefficients(
    const std::vector<float>& x) {
  static_assert(kNumLpcCoefficients == 5);
  std::array<float, 5> corr;
  for (size_t lag = 0; lag < corr.size(); ++lag) {
    float sum = 0.f;
    for (size_t i = 0; i + lag < x.size(); ++i) {
      sum = sum + x[i] * x[i + lag];
    }
    corr[lag] = sum;
  }
  if (corr[0] == 0.f) {
    return {};
  }
  corr[0] *= 1.0001f;
  corr[1] -= corr[1] * 0.000064f;
  corr[2] -= corr[2] * 0.000256f;
  corr[3] -= corr[3] * 0.000576f;
  corr[4] -= corr[4] * 0.001024f;

  // Levinson-Durbin recursion.
  std::array<float, 4> lpc{};
  float error = corr[0];
  for (int i = 0; i < 4; ++i) {
    float reflection = 0.f;
    for (int j = 0; j < i; ++j) {
      reflection += lpc[j] * corr[i - j];
    }
    reflection += corr[i + 1];
    if (std::fabs(error) < 1e-6f) {
      error = std::copysign(1e-6f, error);
    }
    reflection /= -error;
    const std::array<float, 4> previous = lpc;
    lpc[i] = reflection;
    for (int j = 0; j < i; ++j) {
      lpc[j] = previous[j] + reflection * previous[i - 1 - j];
    }
    error -= reflection * reflection * error;
    if (error < 0.001f * corr[0]) {
      break;
    }
  }
  lpc[0] *= 0.9f;
  lpc[1] *= 0.9f * 0.9f;
  lpc[2] *= 0.9f * 0.9f * 0.9f;
  lpc[3] *= 0.9f * 0.9f * 0.9f * 0.9f;
  return {lpc[0] + 0.8f, lpc[1] + 0.8f * lpc[0], lpc[2] + 0.8f * lpc[1],
          lpc[3] + 0.8f * lpc[2], 0.8f * lpc[3]};
}

bool CheckLpcCoefficients(int size, float scale, std::mt19937* random) {
  std::uniform_real_distribution<float> uniform(-1.f, 1.f);
  std::vector<float> x(size);
  float previous = 0.f;
  for (float& v : x) {
    previous = 0.9f * previous + uniform(*random);
    v = scale * previous;
  }
  std::array<float, kNumLpcCoefficients> lpc;
  webrtc::rnn_vad::ComputeAndPostProcessLpcCoefficients(x, lpc);
  if (!Matches(lpc, ExpectedLpcCoefficients(x))) {
    printf("FAILED: LPC coefficients, size %d, scale %g\n", size, scale);
    return false;
  }
  return true;
}

// Gets the weight of each FFT coefficient from the response to an impulse.
bool GetWeights(const webrtc::rnn_vad::SpectralCorrelator& correlator,
                std::array<float, kNumBins>* weights) {
  constexpr auto kBandSizes = webrtc::rnn_vad::GetOpusScaleNumBins24kHz20ms();
  int k = 0;
  for (size_t band = 0; band < kBandSizes.size(); ++band) {
    for (int j = 0; j < kBandSizes[band]; ++j, ++k) {
      std::vector<float> x(kFrameSize20ms24kHz, 0.f);
      x[2 * k] = 1.f;
      std::array<float, kOpusBands24kHz> corr;
      corr.fill(-1.f);
      correlator.ComputeAutoCorrelation(x, corr);
      (*weights)[k] = corr[band + 1];
      // The bands are triangular filters. The first band only gets half of its
      // contribution and is multiplied by 2.
      const float expected = static_cast<float>(j) / kBandSizes[band];
      for (int i = 0; i < kOpusBands24kHz; ++i) {
        float expected_corr = 0.f;
        if (i == static_cast<int>(band)) {
          expected_corr = (1.f - expected) * (i == 0 ? 2.f : 1.f);
        } else if (i == static_cast<int>(band) + 1) {
          expected_corr = expected;
        }
        if (!(std::fabs(corr[i] - expected_corr) < 1e-5f)) {
          printf("FAILED: impulse %d, band %d: %f, expected %f\n", k, i,
                 corr[i], expected_corr);
          return false;
        }
      }
    }
  }
  return k == kNumBins;
}

bool CheckCrossCorrelation(
    const webrtc::rnn_vad::SpectralCorrelator& correlator,
    const std::array<float, kNumBins>& weights,
    std::mt19937* random) {
  constexpr auto kBandSizes = webrtc::rnn_vad::GetOpusScaleNumBins24kHz20ms();
  std::uniform_real_distribution<float> uniform(-1000.f, 1000.f);
  std::vector<float> x(kFrameSize20ms24kHz);
  std::vector<float> y(kFrameSize20ms24kHz);
  for (int i = 0; i < kFrameSize20ms24kHz; ++i) {
    x[i] = i == 1 ? 0.f : uniform(*random);
    y[i] = i == 1 ? 0.f : uniform(*random);
  }
  std::array<float, kOpusBands24kHz> expected{};
  int k = 0;
  for (size_t band = 0; band < kBandSizes.size(); ++band) {
    for (int j = 0; j < kBandSizes[band]; ++j, ++k) {
      const float v = x[2 * k] * y[2 * k] + x[2 * k + 1] * y[2 * k + 1];
      const float weighted = weights[k] * v;
      expected[band] += v - weighted;
      expected[band + 1] += weighted;
    }
  }
  expected[0] *= 2.f;
  std::array<float, kOpusBands24kHz> corr;
  correlator.ComputeCrossCorrelation(x, y, corr);
  if (!Matches(corr, expected)) {
    printf("FAILED: cross-correlation\n");
    return false;
  }
  return true;
}

}  // namespace

int main() {
  std::mt19937 random(1);
  int num_failed = 0;
  for (int size = kNumLpcCoefficients + 1; size < 80; ++size) {
    num_failed += !CheckLpcCoefficients(size, 1.f, &random);
  }
  for (float scale : {0.f, 1e-20f, 1e-3f, 1.f, 32768.f}) {
    for (int trial = 0; trial < 200; ++trial) {
      num_failed +=
          !CheckLpcCoefficients(webrtc::rnn_vad::kBufSize24kHz, scale, &random);
    }
  }
  const webrtc::rnn_vad::SpectralCorrelator correlator;
  std::array<float, kNumBins> weights;
  if (GetWeights(correlator, &weights)) {
    for (int trial = 0; trial < 1000; ++trial) {
      num_failed += !CheckCrossCorrelation(correlator, weights, &random);
    }
  } else {
    ++num_failed;
  }
  printf("%d checks failed\n", num_failed);
  return num_failed == 0 ? 0 : 1;
}
