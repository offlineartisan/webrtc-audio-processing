// Checks that the int16 versions of ProcessStream() and ProcessReverseStream()
// write their output when no submodule processes the audio.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "api/audio/audio_processing.h"

namespace {

constexpr int16_t kUnwritten = 12345;
constexpr int16_t kInput = 1000;

using ProcessFunction =
    int (webrtc::AudioProcessing::*)(const int16_t* const,
                                     const webrtc::StreamConfig&,
                                     const webrtc::StreamConfig&,
                                     int16_t* const);

// Processes constant audio with `process`. The output must have the value of
// the input, also when the sample rate or the number of channels changes.
bool Check(const char* name,
           ProcessFunction process,
           const webrtc::StreamConfig& input_config,
           const webrtc::StreamConfig& output_config) {
  // A default configuration has no active submodules.
  rtc::scoped_refptr<webrtc::AudioProcessing> apm =
      webrtc::AudioProcessingBuilder().Create();
  const std::vector<int16_t> input(input_config.num_samples(), kInput);
  std::vector<int16_t> output(output_config.num_samples());
  int error = 0;
  // Let the resampler settle.
  for (int frame = 0; frame < 10; ++frame) {
    std::fill(output.begin(), output.end(), kUnwritten);
    error |= ((*apm).*process)(input.data(), input_config, output_config,
                               output.data());
  }
  int max_diff = 0;
  for (int16_t v : output) {
    max_diff = std::max(max_diff, std::abs(v - kInput));
  }
  const int tolerance =
      input_config.sample_rate_hz() == output_config.sample_rate_hz() ? 0 : 5;
  const bool ok = error == 0 && max_diff <= tolerance;
  printf("%s: %s, %d Hz x %zu to %d Hz x %zu: error %d, max difference %d\n",
         ok ? "ok" : "FAILED", name, input_config.sample_rate_hz(),
         input_config.num_channels(), output_config.sample_rate_hz(),
         output_config.num_channels(), error, max_diff);
  return ok;
}

}  // namespace

int main() {
  const webrtc::StreamConfig formats[][2] = {
      {{16000, 1}, {16000, 1}}, {{48000, 2}, {48000, 2}},
      {{48000, 1}, {16000, 1}}, {{16000, 1}, {48000, 1}},
      {{48000, 2}, {48000, 1}}, {{44100, 2}, {48000, 1}},
  };
  bool ok = true;
  for (const auto& format : formats) {
    ok &= Check("ProcessStream", &webrtc::AudioProcessing::ProcessStream,
                format[0], format[1]);
    ok &= Check("ProcessReverseStream",
                &webrtc::AudioProcessing::ProcessReverseStream, format[0],
                format[1]);
  }
  return ok ? 0 : 1;
}
