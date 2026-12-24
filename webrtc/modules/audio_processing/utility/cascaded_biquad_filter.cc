/*
 *  Copyright (c) 2016 The WebRTC project authors. All Rights Reserved.
 *
 *  Use of this source code is governed by a BSD-style license
 *  that can be found in the LICENSE file in the root of the source
 *  tree. An additional intellectual property rights grant can be found
 *  in the file PATENTS.  All contributing project authors may
 *  be found in the AUTHORS file in the root of the source tree.
 */
#include "modules/audio_processing/utility/cascaded_biquad_filter.h"

// Defines WEBRTC_ARCH_X86_FAMILY, used below.
#include "rtc_base/system/arch.h"

#if defined(WEBRTC_ARCH_X86_FAMILY) && !defined(WAP_DISABLE_INLINE_SSE)
#include <emmintrin.h>
#endif
#include <algorithm>
#include <array>

#include "rtc_base/checks.h"

namespace webrtc {

CascadedBiQuadFilter::BiQuadParam::BiQuadParam(std::complex<float> zero,
                                               std::complex<float> pole,
                                               float gain,
                                               bool mirror_zero_along_i_axis)
    : zero(zero),
      pole(pole),
      gain(gain),
      mirror_zero_along_i_axis(mirror_zero_along_i_axis) {}

CascadedBiQuadFilter::BiQuadParam::BiQuadParam(const BiQuadParam&) = default;

CascadedBiQuadFilter::BiQuad::BiQuad(
    const CascadedBiQuadFilter::BiQuadParam& param)
    : x(), y() {
  float z_r = std::real(param.zero);
  float z_i = std::imag(param.zero);
  float p_r = std::real(param.pole);
  float p_i = std::imag(param.pole);
  float gain = param.gain;

  if (param.mirror_zero_along_i_axis) {
    // Assuming zeroes at z_r and -z_r.
    RTC_DCHECK(z_i == 0.f);
    coefficients.b[0] = gain * 1.f;
    coefficients.b[1] = 0.f;
    coefficients.b[2] = gain * -(z_r * z_r);
  } else {
    // Assuming zeros at (z_r + z_i*i) and (z_r - z_i*i).
    coefficients.b[0] = gain * 1.f;
    coefficients.b[1] = gain * -2.f * z_r;
    coefficients.b[2] = gain * (z_r * z_r + z_i * z_i);
  }

  // Assuming poles at (p_r + p_i*i) and (p_r - p_i*i).
  coefficients.a[0] = -2.f * p_r;
  coefficients.a[1] = p_r * p_r + p_i * p_i;
}

void CascadedBiQuadFilter::BiQuad::BiQuad::Reset() {
  x[0] = x[1] = y[0] = y[1] = 0.f;
}

CascadedBiQuadFilter::CascadedBiQuadFilter(
    const CascadedBiQuadFilter::BiQuadCoefficients& coefficients,
    size_t num_biquads)
    : biquads_(num_biquads, BiQuad(coefficients)) {}

CascadedBiQuadFilter::CascadedBiQuadFilter(
    const std::vector<CascadedBiQuadFilter::BiQuadParam>& biquad_params) {
  for (const auto& param : biquad_params) {
    biquads_.push_back(BiQuad(param));
  }
}

CascadedBiQuadFilter::~CascadedBiQuadFilter() = default;

void CascadedBiQuadFilter::Process(rtc::ArrayView<const float> x,
                                   rtc::ArrayView<float> y) {
  if (biquads_.size() > 0) {
    ApplyBiQuads(x, y);
  } else {
    std::copy(x.begin(), x.end(), y.begin());
  }
}

void CascadedBiQuadFilter::Process(rtc::ArrayView<float> y) {
  if (biquads_.size() > 0) {
    ApplyBiQuads(y, y);
  }
}

void CascadedBiQuadFilter::Reset() {
  for (auto& biquad : biquads_) {
    biquad.Reset();
  }
}

void CascadedBiQuadFilter::ApplyBiQuads(rtc::ArrayView<const float> x,
                                        rtc::ArrayView<float> y) {
  RTC_DCHECK_EQ(x.size(), y.size());
  size_t k = 0;
#if defined(WEBRTC_ARCH_X86_FAMILY) && !defined(WAP_DISABLE_INLINE_SSE)
  while (biquads_.size() - k >= 2 && x.size() >= kMinSizeSse2) {
    const rtc::ArrayView<const float> input = k == 0 ? x : y;
    switch (biquads_.size() - k) {
      case 2:
        ApplyBiQuadsSse2<2>(input, y, &biquads_[k]);
        k += 2;
        break;
      case 3:
        ApplyBiQuadsSse2<3>(input, y, &biquads_[k]);
        k += 3;
        break;
      default:
        ApplyBiQuadsSse2<4>(input, y, &biquads_[k]);
        k += 4;
    }
  }
#endif
  for (; k < biquads_.size(); ++k) {
    ApplyBiQuad(k == 0 ? x : y, y, &biquads_[k]);
  }
}

#if defined(WEBRTC_ARCH_X86_FAMILY) && !defined(WAP_DISABLE_INLINE_SSE)
template <size_t kNumBiQuads>
void CascadedBiQuadFilter::ApplyBiQuadsSse2(rtc::ArrayView<const float> x,
                                            rtc::ArrayView<float> y,
                                            BiQuad* biquads) {
  static_assert(kNumBiQuads >= 2 && kNumBiQuads <= 4);
  // Vector lane j runs biquad j, `kLag` samples behind biquad j - 1. Each lane
  // then only depends on vectors that were computed at least two iterations
  // earlier for its input, and the biquads run in parallel. Every biquad does
  // the same operations in the same order as in ApplyBiQuad().
  constexpr size_t kLag = 2;
  constexpr size_t kTotalLag = kLag * (kNumBiQuads - 1);
  static_assert(kTotalLag < kMinSizeSse2);
  RTC_DCHECK_GE(x.size(), kMinSizeSse2);

  // Let each biquad get ahead of the next one.
  std::array<float, kTotalLag> edge;
  std::copy_n(x.begin(), kTotalLag, edge.begin());
  for (size_t j = 0; j + 1 < kNumBiQuads; ++j) {
    const rtc::ArrayView<float> v(edge.data(), kTotalLag - kLag * j);
    ApplyBiQuad(v, v, &biquads[j]);
  }

  // Collect the coefficients and the states of all biquads in vectors.
  alignas(16) float b[3][4] = {};
  alignas(16) float a[2][4] = {};
  alignas(16) float state_x[2][4] = {};
  alignas(16) float state_y[2][4] = {};
  for (size_t j = 0; j < kNumBiQuads; ++j) {
    for (size_t i = 0; i < 3; ++i) {
      b[i][j] = biquads[j].coefficients.b[i];
    }
    for (size_t i = 0; i < 2; ++i) {
      a[i][j] = biquads[j].coefficients.a[i];
      state_x[i][j] = biquads[j].x[i];
      state_y[i][j] = biquads[j].y[i];
    }
  }
  const __m128 b_0 = _mm_load_ps(b[0]);
  const __m128 b_1 = _mm_load_ps(b[1]);
  const __m128 b_2 = _mm_load_ps(b[2]);
  const __m128 a_0 = _mm_load_ps(a[0]);
  const __m128 a_1 = _mm_load_ps(a[1]);
  __m128 m_x_0 = _mm_load_ps(state_x[0]);
  __m128 m_x_1 = _mm_load_ps(state_x[1]);
  __m128 m_y_0 = _mm_load_ps(state_y[0]);
  __m128 m_y_1 = _mm_load_ps(state_y[1]);

  for (size_t k = kTotalLag; k < x.size(); ++k) {
    // The input of biquad 0 is x[k]. The input of the other biquads is the
    // output of the preceding biquad from `kLag` iterations earlier.
    const __m128 in =
        _mm_move_ss(_mm_shuffle_ps(m_y_1, m_y_1, _MM_SHUFFLE(2, 1, 0, 0)),
                    _mm_load_ss(&x[k]));
    __m128 out = _mm_add_ps(_mm_mul_ps(b_0, in), _mm_mul_ps(b_1, m_x_0));
    out = _mm_add_ps(out, _mm_mul_ps(b_2, m_x_1));
    out = _mm_sub_ps(out, _mm_mul_ps(a_0, m_y_0));
    out = _mm_sub_ps(out, _mm_mul_ps(a_1, m_y_1));
    m_x_1 = m_x_0;
    m_x_0 = in;
    m_y_1 = m_y_0;
    m_y_0 = out;
    constexpr int kLast = kNumBiQuads - 1;
    _mm_store_ss(
        &y[k - kTotalLag],
        _mm_shuffle_ps(out, out, _MM_SHUFFLE(kLast, kLast, kLast, kLast)));
  }

  _mm_store_ps(state_x[0], m_x_0);
  _mm_store_ps(state_x[1], m_x_1);
  _mm_store_ps(state_y[0], m_y_0);
  _mm_store_ps(state_y[1], m_y_1);
  for (size_t j = 0; j < kNumBiQuads; ++j) {
    for (size_t i = 0; i < 2; ++i) {
      biquads[j].x[i] = state_x[i][j];
      biquads[j].y[i] = state_y[i][j];
    }
  }

  // Let each biquad process the samples where it is behind the first one. The
  // last outputs of the preceding biquad are its first inputs.
  for (size_t j = 1; j < kNumBiQuads; ++j) {
    std::copy_backward(edge.begin(), edge.begin() + kLag * (j - 1),
                       edge.begin() + kLag * j);
    edge[0] = state_y[1][j - 1];
    edge[1] = state_y[0][j - 1];
    const rtc::ArrayView<float> v(edge.data(), kLag * j);
    ApplyBiQuad(v, v, &biquads[j]);
  }
  std::copy(edge.begin(), edge.end(), y.end() - kTotalLag);
}
#endif

void CascadedBiQuadFilter::ApplyBiQuad(rtc::ArrayView<const float> x,
                                       rtc::ArrayView<float> y,
                                       CascadedBiQuadFilter::BiQuad* biquad) {
  RTC_DCHECK_EQ(x.size(), y.size());
  const float c_a_0 = biquad->coefficients.a[0];
  const float c_a_1 = biquad->coefficients.a[1];
  const float c_b_0 = biquad->coefficients.b[0];
  const float c_b_1 = biquad->coefficients.b[1];
  const float c_b_2 = biquad->coefficients.b[2];
  float m_x_0 = biquad->x[0];
  float m_x_1 = biquad->x[1];
  float m_y_0 = biquad->y[0];
  float m_y_1 = biquad->y[1];
  for (size_t k = 0; k < x.size(); ++k) {
    const float tmp = x[k];
    y[k] = c_b_0 * tmp + c_b_1 * m_x_0 + c_b_2 * m_x_1 - c_a_0 * m_y_0 -
           c_a_1 * m_y_1;
    m_x_1 = m_x_0;
    m_x_0 = tmp;
    m_y_1 = m_y_0;
    m_y_0 = y[k];
  }
  biquad->x[0] = m_x_0;
  biquad->x[1] = m_x_1;
  biquad->y[0] = m_y_0;
  biquad->y[1] = m_y_1;
}

}  // namespace webrtc
