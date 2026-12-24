// Checks the AVX2 code of the AEC3 matched filter against slower ways to get
// the same results. All results have to be bit-exact.

#include "modules/audio_processing/aec3/matched_filter.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include "system_wrappers/include/cpu_features_wrapper.h"

#if defined(WEBRTC_ARCH_X86_FAMILY)
namespace {

constexpr int kSubBlockSize = 16;

bool SameBits(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() &&
         std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

struct Result {
  std::vector<float> h;
  std::vector<float> accumulated_error;
  float error_sum = 0.f;
  bool filters_updated = false;
};

void RunCore(size_t x_start_index,
             float threshold,
             const std::vector<float>& x,
             rtc::ArrayView<const float> y,
             bool compute_accumulated_error,
             Result* result) {
  std::vector<float> scratch(result->h.size());
  webrtc::aec3::MatchedFilterCore_AVX2(
      x_start_index, threshold, /*smoothing=*/0.7f, x, y, result->h,
      &result->filters_updated, &result->error_sum, compute_accumulated_error,
      result->accumulated_error, scratch);
}

// The filter update of a sample can be combined with the filtering of the next
// sample of the same call. Calls with a single sample never do that.
bool CheckCore(int h_size, int trial, std::mt19937* random) {
  std::uniform_real_distribution<float> uniform(-1.f, 1.f);
  const int x_size = h_size + 16 * ((*random)() % 40 + 2);
  std::vector<float> x(x_size);
  for (float& v : x) {
    v = 10000.f * uniform(*random);
  }
  std::vector<float> y(kSubBlockSize);
  for (float& v : y) {
    v = 10000.f * uniform(*random);
    // Let some samples saturate, so that their update is skipped.
    if (trial % 3 == 1 && uniform(*random) > 0.6f) {
      v = v > 0.f ? 32000.f : -32000.f;
    }
  }
  // Use a threshold that is close to the energy of `x`, so that some updates
  // are skipped.
  float threshold = h_size * 150.f * 150.f;
  if (trial % 3 == 2) {
    threshold = h_size * 10000.f * 10000.f / 3.f;
  }
  Result initial;
  initial.h.resize(h_size);
  for (float& v : initial.h) {
    v = 0.01f * uniform(*random);
  }
  initial.accumulated_error.resize(h_size / 4);

  // Cover windows that wrap around, that reach index 0, and all others.
  size_t start = (*random)() % x_size;
  if (trial % 4 == 1) {
    start = (*random)() % kSubBlockSize;
  } else if (trial % 4 == 2) {
    start = x_size - h_size + (*random)() % kSubBlockSize;
  }

  Result combined = initial;
  RunCore(start, threshold, x, y, false, &combined);
  Result single = initial;
  size_t index = start;
  for (int i = 0; i < kSubBlockSize; ++i) {
    RunCore(index, threshold, x, rtc::ArrayView<const float>(&y[i], 1), false,
            &single);
    index = index > 0 ? index - 1 : x_size - 1;
  }
  if (!SameBits(combined.h, single.h) ||
      combined.error_sum != single.error_sum ||
      combined.filters_updated != single.filters_updated) {
    printf("FAILED: core, filter size %d, trial %d\n", h_size, trial);
    return false;
  }
  return true;
}

// With the accumulated error, windows that wrap around are first copied, and
// are then processed without combining any steps. Rotate the circular buffer to
// get such windows for the same signal.
bool CheckCoreAccumulatedError(int h_size, int trial, std::mt19937* random) {
  std::uniform_real_distribution<float> uniform(-1.f, 1.f);
  const int x_size = h_size + 16 * ((*random)() % 40 + 2);
  std::vector<float> x(x_size);
  for (float& v : x) {
    v = 10000.f * uniform(*random);
  }
  std::vector<float> y(kSubBlockSize);
  for (float& v : y) {
    v = 10000.f * uniform(*random);
    if (trial % 3 == 1 && uniform(*random) > 0.6f) {
      v = v > 0.f ? 32000.f : -32000.f;
    }
  }
  const float threshold =
      h_size * (trial % 3 == 2 ? 10000.f * 10000.f / 3.f : 150.f * 150.f);
  Result initial;
  initial.h.resize(h_size);
  for (float& v : initial.h) {
    v = 0.01f * uniform(*random);
  }
  initial.accumulated_error.resize(h_size / 4);

  // The first window does not wrap around. If the start index is small, the
  // index reaches 0 and the last windows do.
  const int start =
      (*random)() % (trial % 2 == 0 ? kSubBlockSize : x_size - h_size + 1);
  Result combined = initial;
  RunCore(start, threshold, x, y, true, &combined);

  // All windows wrap around with this start index.
  const int wrapped_start = x_size - 1 - (*random)() % (h_size - kSubBlockSize);
  std::vector<float> rotated(x_size);
  for (int k = 0; k < x_size; ++k) {
    rotated[(k + wrapped_start - start + x_size) % x_size] = x[k];
  }
  Result copied = initial;
  RunCore(wrapped_start, threshold, rotated, y, true, &copied);

  if (!SameBits(combined.h, copied.h) ||
      !SameBits(combined.accumulated_error, copied.accumulated_error) ||
      combined.error_sum != copied.error_sum ||
      combined.filters_updated != copied.filters_updated) {
    printf("FAILED: accumulated error, filter size %d, trial %d\n", h_size,
           trial);
    return false;
  }
  return true;
}

// Compares the results with a direct implementation in double precision, which
// can only be done approximately.
bool CheckAccuracy(int h_size,
                   bool compute_accumulated_error,
                   std::mt19937* random) {
  std::uniform_real_distribution<float> uniform(-1.f, 1.f);
  const int x_size = 3 * h_size;
  std::vector<float> x(x_size);
  for (float& v : x) {
    v = 10000.f * uniform(*random);
  }
  std::vector<float> y(kSubBlockSize);
  for (float& v : y) {
    v = 10000.f * uniform(*random);
  }
  Result result;
  result.h.resize(h_size);
  for (float& v : result.h) {
    v = 0.01f * uniform(*random);
  }
  result.accumulated_error.resize(h_size / 4);

  int index = (*random)() % x_size;
  std::vector<double> h(result.h.begin(), result.h.end());
  RunCore(index, h_size * 150.f * 150.f, x, y, compute_accumulated_error,
          &result);

  std::vector<double> accumulated_error(h_size / 4);
  double error_sum = 0.;
  for (float y_i : y) {
    double x2_sum = 0.;
    double s = 0.;
    for (int k = 0; k < h_size; ++k) {
      const double x_k = x[(index + k) % x_size];
      x2_sum += x_k * x_k;
      s += h[k] * x_k;
      if (k % 4 == 3) {
        accumulated_error[k / 4] += (s - y_i) * (s - y_i);
      }
    }
    const double e = y_i - s;
    error_sum += e * e;
    for (int k = 0; k < h_size; ++k) {
      h[k] += 0.7f * e / x2_sum * x[(index + k) % x_size];
    }
    index = index > 0 ? index - 1 : x_size - 1;
  }

  double max_h_diff = 0.;
  for (int k = 0; k < h_size; ++k) {
    max_h_diff = std::max(max_h_diff, std::fabs(result.h[k] - h[k]));
  }
  double max_error_diff = std::fabs(result.error_sum / error_sum - 1.);
  if (compute_accumulated_error) {
    for (int k = 0; k < h_size / 4; ++k) {
      max_error_diff = std::max(
          max_error_diff,
          std::fabs(result.accumulated_error[k] / accumulated_error[k] - 1.));
    }
  }
  if (!(max_h_diff < 1e-6) || !(max_error_diff < 1e-4)) {
    printf("FAILED: accuracy, filter size %d, differences %g and %g\n", h_size,
           max_h_diff, max_error_diff);
    return false;
  }
  return true;
}

// Compares the peak index with that of the generic code.
bool CheckPeakIndex(int trial, std::mt19937* random) {
  std::uniform_real_distribution<float> uniform(-1.f, 1.f);
  const int size =
      trial % 5 == 0 ? (*random)() % 70 : 16 * ((*random)() % 9 + 1);
  std::vector<float> h(size);
  for (float& v : h) {
    v = uniform(*random);
    switch (trial % 4) {
      case 0:
        break;
      case 1:  // Several elements with the same magnitude.
        v = std::floor(4.f * v);
        break;
      case 2:
        v = v > 0.8f ? std::numeric_limits<float>::quiet_NaN() : v;
        break;
      case 3:  // Infinity, and squares that are denormal or zero.
        v = v > 0.9f ? std::numeric_limits<float>::infinity()
                     : 1e-23f * std::floor(3.f * v);
    }
  }
  const size_t expected = webrtc::aec3::MaxSquarePeakIndex(h);
  const size_t index = webrtc::aec3::MaxSquarePeakIndex_AVX2(h);
  if (index != expected) {
    printf("FAILED: peak index, size %d, trial %d: %zu, expected %zu\n", size,
           trial, index, expected);
    return false;
  }
  return true;
}

}  // namespace

int main() {
  if (!webrtc::GetCPUInfo(webrtc::kAVX2) ||
      !webrtc::GetCPUInfo(webrtc::kFMA3)) {
    printf("AVX2 is not available\n");
    return 77;  // Skipped.
  }
  std::mt19937 random(1);
  int num_failed = 0;
  for (int trial = 0; trial < 3000; ++trial) {
    for (int h_size : {32, 256, 512}) {
      num_failed += !CheckCore(h_size, trial, &random);
      num_failed += !CheckCoreAccumulatedError(h_size, trial, &random);
      num_failed += !CheckAccuracy(h_size, trial % 2 == 0, &random);
    }
    // The filter update cannot be combined for this size.
    num_failed += !CheckCore(40, trial, &random);
  }
  for (int trial = 0; trial < 100000; ++trial) {
    num_failed += !CheckPeakIndex(trial, &random);
  }
  printf("%d checks failed\n", num_failed);
  return num_failed == 0 ? 0 : 1;
}
#else
int main() {
  return 77;  // Skipped.
}
#endif
