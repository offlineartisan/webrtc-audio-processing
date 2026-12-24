# Regression tests. Each test is a program that returns 0 on success.
tests = [
  'emulated_mic_gain_muted_output',
]

foreach name : tests
  test(name,
    executable(name + '_test',
      name + '_test.cc',
      install: false,
      cpp_args: platform_cflags + os_cflags + arch_cflags,
      include_directories: webrtc_inc,
      dependencies: [audio_processing_dep, absl_dep]
    )
  )
endforeach
