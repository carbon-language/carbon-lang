# Measure a mixed Carbon and C++ kernel

<!--
Part of the Carbon Language project, under the Apache License v2.0 with LLVM
Exceptions. See /LICENSE for license information.
SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

This benchmark replaces a C++ fixed-point Mandelbrot kernel with Carbon while
keeping the C++ driver, image coordinates, iteration limits and checksums the
same. The driver accepts either callback by function pointer. Select one, two
or four pixels per group in either language. Grouped kernels advance adjacent
pixels together until the first escapes, then finish the remaining pixels
individually.

Use Linux, CMake 3.20 or newer, Ninja, and a Carbon toolchain with bundled
Clang. From this directory, set `CARBON` to an absolute path to the
toolchain's `bin/carbon` launcher. Build both variants with the same LLVM tools.

```bash
CXX=$("$CARBON" config --json | python3 -c \
  'import json,sys; print(json.load(sys.stdin)["LLVM_BINDIR"] + "/clang++")')
work=$(mktemp -d)
for variant in cpp mixed; do
  for pixels in 1 2 4; do
    build="$work/$variant-$pixels"
    cmake -S . -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CXX_COMPILER="$CXX" -DVARIANT="$variant" \
      -DPIXELS_PER_GROUP="$pixels" -DCARBON_EXECUTABLE="$CARBON"
    cmake --build "$build" --parallel 2
    ctest --test-dir "$build" --output-on-failure
  done
done
```

Run an executable directly to see four image checksums on standard output and
elapsed nanoseconds and the callback count on standard error. Each invocation
processes the same pixels in the same order. Tile mode calls the kernel four
times. Row mode calls it 1,478 times.

```bash
BENCH_CALLBACK_MODE=tile "$work/mixed-4/mandelbrot_bench"
BENCH_CALLBACK_MODE=row "$work/cpp-4/mandelbrot_bench"
python3 verify_reference.py --all
```

The measured interval includes kernel calls and checksum accumulation. Printing
is outside that interval. Compare matching build settings and group sizes,
alternate run order, and report repeated within-trial differences. Clean builds
and single-file rebuilds can be timed separately with Ninja.
