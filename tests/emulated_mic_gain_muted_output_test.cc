// Checks that audio can be processed while the capture output is unused, when
// the input volume controller of AGC2 controls the emulated analog mic gain.
// AGC2 then does not run, and gives no input volume recommendation.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "api/audio/audio_processing.h"

namespace {

constexpr int kSampleRateHz = 48000;
constexpr int kInitialLevel = 100;

// Processes `num_frames` frames of a quiet tone and returns the peak of the
// last frame.
float Process(webrtc::AudioProcessing& apm, int num_frames) {
  const webrtc::StreamConfig stream_config(kSampleRateHz, 1);
  std::vector<float> audio(stream_config.num_frames());
  float* const audio_p = audio.data();
  for (int frame = 0; frame < num_frames; ++frame) {
    for (size_t i = 0; i < audio.size(); ++i) {
      audio[i] = 0.1f * std::sin(0.13089969f * i);  // 1 kHz.
    }
    apm.ProcessStream(&audio_p, stream_config, stream_config, &audio_p);
  }
  float peak = 0.f;
  for (float v : audio) {
    peak = std::max(peak, std::fabs(v));
  }
  return peak;
}

}  // namespace

int main() {
  webrtc::AudioProcessing::Config config;
  config.capture_level_adjustment.enabled = true;
  config.capture_level_adjustment.analog_mic_gain_emulation.enabled = true;
  config.capture_level_adjustment.analog_mic_gain_emulation.initial_level =
      kInitialLevel;
  config.gain_controller2.enabled = true;
  config.gain_controller2.input_volume_controller.enabled = true;
  rtc::scoped_refptr<webrtc::AudioProcessing> apm =
      webrtc::AudioProcessingBuilder().SetConfig(config).Create();

  const float peak_before = Process(*apm, 5);
  apm->set_output_will_be_muted(true);
  Process(*apm, 5);
  apm->set_output_will_be_muted(false);
  const float peak_after = Process(*apm, 5);

  // The emulated gain must not change because of the frames in between.
  const float expected_peak = 0.1f * kInitialLevel / 255.f;
  printf("peak %f before, %f after, expected %f\n", peak_before, peak_after,
         expected_peak);
  const bool ok = std::fabs(peak_before - expected_peak) < 0.001f &&
                  std::fabs(peak_after - expected_peak) < 0.001f;
  return ok ? 0 : 1;
}
