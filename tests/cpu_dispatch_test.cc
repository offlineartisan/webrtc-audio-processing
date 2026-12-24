// Runs the code that is selected with runtime CPU detection. Fails with an
// illegal instruction if the library selects code that the CPU does not
// support.

#include <cstdio>
#include <vector>

#include "api/audio/audio_processing.h"
#include "modules/audio_processing/aec3/aec3_common.h"
#include "modules/audio_processing/agc2/cpu_features.h"
#include "system_wrappers/include/cpu_features_wrapper.h"

int main() {
#if defined(WEBRTC_ARCH_X86_FAMILY)
  const bool avx2 = webrtc::GetCPUInfo(webrtc::kAVX2) != 0;
  const bool fma3 = webrtc::GetCPUInfo(webrtc::kFMA3) != 0;
  const bool aec3_avx2 =
      webrtc::DetectOptimization() == webrtc::Aec3Optimization::kAvx2;
  const bool agc2_avx2 = webrtc::GetAvailableCpuFeatures().avx2;
  printf("CPU: AVX2 %d, FMA3 %d. Selected AVX2 code: AEC3 %d, AGC2 %d\n", avx2,
         fma3, aec3_avx2, agc2_avx2);
  fflush(stdout);
  if (aec3_avx2 != (avx2 && fma3) || agc2_avx2 != (avx2 && fma3)) {
    return 1;
  }
#endif

  webrtc::AudioProcessing::Config config;
  config.echo_canceller.enabled = true;
  config.noise_suppression.enabled = true;
  config.gain_controller2.enabled = true;
  config.gain_controller2.adaptive_digital.enabled = true;
  config.high_pass_filter.enabled = true;
  rtc::scoped_refptr<webrtc::AudioProcessing> apm =
      webrtc::AudioProcessingBuilder().SetConfig(config).Create();
  const webrtc::StreamConfig stream_config(48000, 1);
  std::vector<float> audio(stream_config.num_frames());
  float* const audio_p = audio.data();
  unsigned seed = 1;
  for (int frame = 0; frame < 100; ++frame) {
    for (float& v : audio) {
      seed = seed * 1103515245u + 12345u;
      v = 0.1f * (static_cast<int>((seed >> 16) & 0x7fff) / 16384.f - 1.f);
    }
    if (apm->ProcessReverseStream(&audio_p, stream_config, stream_config,
                                  &audio_p) != 0 ||
        apm->ProcessStream(&audio_p, stream_config, stream_config, &audio_p) !=
            0) {
      return 1;
    }
  }
  return 0;
}
