// Checks that CascadedBiQuadFilter gives the same output as a chain of filters
// that have one biquad each. All results have to be bit-exact.

#include "modules/audio_processing/utility/cascaded_biquad_filter.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

namespace {

using webrtc::CascadedBiQuadFilter;

// Uses the poles and zeros of the AEC3 decimator filters, among others.
const CascadedBiQuadFilter::BiQuadParam kSections[] = {
    {{-1.0f, 0.0f}, {0.13833231f, 0.40743176f}, 0.22711796393486466f},
    {{-1.0f, 0.0f}, {0.5f, 0.6f}, 0.1f},
    {{1.0f, 0.0f}, {0.72712179f, 0.21296904f}, 0.75707637533388494f, true},
    {{0.3f, 0.9f}, {0.1f, -0.8f}, 0.7f},
    {{-0.2f, 0.4f}, {-0.6f, 0.3f}, 0.9f},
    {{1.0f, 0.0f}, {0.98f, 0.01f}, 0.99f, true},
};
constexpr int kMaxBiQuads = 9;

bool Check(int num_biquads,
           const std::vector<int>& frame_sizes,
           bool in_place,
           std::mt19937* random) {
  std::uniform_real_distribution<float> uniform(-32768.f, 32767.f);
  std::vector<CascadedBiQuadFilter::BiQuadParam> params;
  std::vector<std::unique_ptr<CascadedBiQuadFilter>> chain;
  for (int k = 0; k < num_biquads; ++k) {
    params.push_back(kSections[(k + num_biquads) % std::size(kSections)]);
    chain.push_back(std::make_unique<CascadedBiQuadFilter>(
        std::vector<CascadedBiQuadFilter::BiQuadParam>(1, params.back())));
  }
  CascadedBiQuadFilter filter(params);

  // Test the state after a reset as well.
  for (int pass = 0; pass < 2; ++pass) {
    for (size_t frame = 0; frame < frame_sizes.size(); ++frame) {
      std::vector<float> x(frame_sizes[frame]);
      for (float& v : x) {
        v = uniform(*random);
      }
      std::vector<float> expected = x;
      for (auto& single : chain) {
        single->Process(expected);
      }
      std::vector<float> y = x;
      if (in_place) {
        filter.Process(y);
      } else {
        std::fill(y.begin(), y.end(), 0.f);
        filter.Process(x, y);
      }
      if (std::memcmp(y.data(), expected.data(), y.size() * sizeof(float)) !=
          0) {
        printf("FAILED: %d biquads, frame %zu of size %zu, in place %d\n",
               num_biquads, frame, y.size(), in_place);
        return false;
      }
    }
    filter.Reset();
    for (auto& single : chain) {
      single->Reset();
    }
  }
  return true;
}

}  // namespace

int main() {
  std::mt19937 random(1);
  int num_failed = 0;
  for (int num_biquads = 0; num_biquads <= kMaxBiQuads; ++num_biquads) {
    for (bool in_place : {false, true}) {
      // The frame sizes that are used in the library.
      num_failed +=
          !Check(num_biquads, std::vector<int>(20, 64), in_place, &random);
      num_failed +=
          !Check(num_biquads, std::vector<int>(20, 160), in_place, &random);
      // Any mix of sizes.
      std::vector<int> sizes;
      for (int size = 1; size < 70; ++size) {
        sizes.push_back(size);
        sizes.push_back(random() % 40 + 1);
      }
      num_failed += !Check(num_biquads, sizes, in_place, &random);
    }
  }
  printf("%d checks failed\n", num_failed);
  return num_failed == 0 ? 0 : 1;
}
