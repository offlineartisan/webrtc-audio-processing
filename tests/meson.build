# Regression tests. Each test is a program that returns 0 on success.
tests = []

# These tests call internal functions, which are not exported on Windows.
if host_system != 'windows'
  tests += [
    'cascaded_biquad_filter',
  ]
endif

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
