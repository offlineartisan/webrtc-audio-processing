// Checks that `echo_canceller.export_linear_aec_output` makes the output of the
// linear AEC filter available.

#include <array>
#include <cstdio>
#include <vector>

#include "api/audio/audio_processing.h"

namespace {

constexpr int kSampleRateHz = 16000;
constexpr int kFrameSize = kSampleRateHz / 100;
// Long enough for AEC3 to detect the stereo content, and to switch to its
// multichannel config.
constexpr int kNumFrames = 300;

void ProcessNoise(webrtc::AudioProcessing& apm, int num_channels) {
  const webrtc::StreamConfig stream_config(kSampleRateHz, num_channels);
  std::vector<std::vector<float>> audio(num_channels,
                                        std::vector<float>(kFrameSize));
  std::vector<float*> channels;
  for (auto& channel : audio) {
    channels.push_back(channel.data());
  }
  unsigned seed = 1;
  for (int frame = 0; frame < kNumFrames; ++frame) {
    for (auto& channel : audio) {
      for (float& v : channel) {
        seed = seed * 1103515245u + 12345u;
        v = 0.1f * (static_cast<int>((seed >> 16) & 0x7fff) / 16384.f - 1.f);
      }
    }
    apm.ProcessReverseStream(channels.data(), stream_config, stream_config,
                             channels.data());
    apm.ProcessStream(channels.data(), stream_config, stream_config,
                      channels.data());
  }
}

// Enables the export when the instance is created, or later.
bool Check(int num_channels, bool enable_later) {
  webrtc::AudioProcessing::Config config;
  config.echo_canceller.enabled = true;
  config.echo_canceller.export_linear_aec_output = !enable_later;
  config.pipeline.multi_channel_render = num_channels > 1;
  config.pipeline.multi_channel_capture = num_channels > 1;
  rtc::scoped_refptr<webrtc::AudioProcessing> apm =
      webrtc::AudioProcessingBuilder().SetConfig(config).Create();
  ProcessNoise(*apm, num_channels);
  if (enable_later) {
    config.echo_canceller.export_linear_aec_output = true;
    apm->ApplyConfig(config);
    ProcessNoise(*apm, num_channels);
  }

  std::vector<std::array<float, kFrameSize>> linear_output(num_channels);
  bool ok = apm->GetLinearAecOutput(linear_output);
  printf("%d channels, enabled %s: returned %s, energy", num_channels,
         enable_later ? "later" : "at creation", ok ? "true" : "false");
  for (const auto& channel : linear_output) {
    float energy = 0.f;
    for (float v : channel) {
      energy += v * v;
    }
    printf(" %f", energy);
    ok &= energy > 0.f;
  }
  printf(": %s\n", ok ? "ok" : "FAILED");
  return ok;
}

}  // namespace

int main() {
  bool ok = true;
  for (int num_channels : {1, 2}) {
    for (bool enable_later : {false, true}) {
      ok &= Check(num_channels, enable_later);
    }
  }
  return ok ? 0 : 1;
}
