# Regression tests. Each test is a program that returns 0 on success.
cpu_dispatch_test = executable('cpu_dispatch_test',
  'cpu_dispatch_test.cc',
  install: false,
  cpp_args: platform_cflags + os_cflags + arch_cflags,
  include_directories: webrtc_inc,
  dependencies: [audio_processing_dep, absl_dep]
)

test('cpu_dispatch', cpu_dispatch_test)

# Emulate CPUs that lack some of the instruction sets.
if host_system == 'linux' and host_machine.cpu_family() == 'x86_64'
  qemu = find_program('qemu-x86_64', 'qemu-x86_64-static', required: false)
  if qemu.found()
    foreach features : ['-fma', '-avx2', '-avx2,-fma']
      test('cpu_dispatch qemu max,' + features, qemu,
        args: ['-cpu', 'max,' + features, cpu_dispatch_test],
        # Only used in sanitizer builds. LeakSanitizer does not work in QEMU.
        env: ['ASAN_OPTIONS=detect_leaks=0'],
        timeout: 300
      )
    endforeach
  endif
endif
