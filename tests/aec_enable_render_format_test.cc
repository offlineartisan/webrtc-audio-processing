// Checks that enabling the echo canceller with ApplyConfig() also updates the
// format of the render audio. The next call may be ProcessReverseStream(),
// which passes the render audio to the echo canceller.

#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "api/audio/audio_processing.h"
#include "modules/audio_processing/audio_buffer.h"

namespace {

struct RenderFormat {
  size_t num_bands = 0;
  size_t num_frames_per_band = 0;
};

// Records the format of the render audio, right before it is passed to the echo
// canceller.
class FormatRecorder : public webrtc::CustomProcessing {
 public:
  explicit FormatRecorder(RenderFormat* format) : format_(format) {}
  void Initialize(int sample_rate_hz, int num_channels) override {}
  void Process(webrtc::AudioBuffer* audio) override {
    format_->num_bands = audio->num_bands();
    format_->num_frames_per_band = audio->num_frames_per_band();
  }
  std::string ToString() const override { return "FormatRecorder"; }

 private:
  RenderFormat* const format_;
};

// Returns true if the echo canceller gets render audio in the capture format.
bool CheckRates(int reverse_rate_hz, int capture_rate_hz) {
  RenderFormat format;
  rtc::scoped_refptr<webrtc::AudioProcessing> apm =
      webrtc::AudioProcessingBuilder()
          .SetRenderPreProcessing(std::make_unique<FormatRecorder>(&format))
          .Create();
  const webrtc::StreamConfig reverse_config(reverse_rate_hz, 1);
  const webrtc::StreamConfig capture_config(capture_rate_hz, 1);
  std::vector<float> reverse(reverse_config.num_frames(), 0.1f);
  std::vector<float> capture(capture_config.num_frames(), 0.1f);
  float* const reverse_p = reverse.data();
  float* const capture_p = capture.data();

  // Start without an echo canceller.
  for (int i = 0; i < 5; ++i) {
    apm->ProcessReverseStream(&reverse_p, reverse_config, reverse_config,
                              &reverse_p);
    apm->ProcessStream(&capture_p, capture_config, capture_config, &capture_p);
  }

  webrtc::AudioProcessing::Config config = apm->GetConfig();
  config.echo_canceller.enabled = true;
  apm->ApplyConfig(config);
  apm->ProcessReverseStream(&reverse_p, reverse_config, reverse_config,
                            &reverse_p);

  // The echo canceller uses 10 ms bands with a sample rate of 16 kHz.
  const size_t expected_num_bands = capture_rate_hz / 16000;
  const bool ok = format.num_bands == expected_num_bands &&
                  format.num_frames_per_band == 160;
  printf(
      "%s: reverse %d Hz, capture %d Hz: %zu bands of %zu samples, expected "
      "%zu bands of 160 samples\n",
      ok ? "ok" : "FAILED", reverse_rate_hz, capture_rate_hz, format.num_bands,
      format.num_frames_per_band, expected_num_bands);
  return ok;
}

}  // namespace

int main() {
  bool ok = true;
  for (int reverse_rate_hz : {8000, 16000, 32000, 48000}) {
    for (int capture_rate_hz : {16000, 32000, 48000}) {
      ok &= CheckRates(reverse_rate_hz, capture_rate_hz);
    }
  }
  return ok ? 0 : 1;
}
