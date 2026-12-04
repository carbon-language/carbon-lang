# Sharing a buffer with `std::span`

<!--
Part of the Carbon Language project, under the Apache License v2.0 with LLVM
Exceptions. See /LICENSE for license information.
SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

This example passes dynamic-extent C++20 spans by value in both directions
on the tested Carbon nightly. Carbon owns the backing array for a mutable
`std::span<std::int32_t>`. A separately compiled C++ library owns the backing
array for a `std::span<const std::int32_t>` and calls Carbon while that array
is alive. Carbon imports both C++ types through the aliases in `span_api.h`.

## Run it

Use the Linux Carbon toolchain from Bash on Linux or WSL. The script builds in
a temporary directory and removes its intermediates after the run. The build
does not require a Carbon source checkout or Bazel.

```sh
CARBON=/path/to/carbon bash run.sh
CARBON=/path/to/carbon bash run.sh --check-gcc-abi
```

`CARBON` is optional if `carbon` is on `PATH`. The second command also requires
stock GCC using libstdc++ (`g++` on `PATH`, or specify `GXX`).

`span_api.cpp` is compiled with the nightly's `carbon clang` and archived into a
static library. `carbon compile` compiles `main.carbon` separately from the
header declarations. `carbon link` puts the two together. Both compilation
steps use C++20 with the same toolchain-supplied libc++.

## What the executable checks

| Exit code | Invariant |
|---|---|
| 1–2 | The imported view has length three and the exact address of Carbon's array. |
| 3 | C++ reads a value written into the array by Carbon after constructing the view. |
| 4 | Carbon reads values written by C++ through the imported view. |
| 5–6 | An offset subview starts at the second element and has length two. After its borrowing function returns, Carbon sees changes to only those two elements. |
| 7–8 | A zero-length view over live data retains that address. A default-constructed empty span instead has a null data pointer. |
| 9 | Filling either empty span leaves the backing storage unchanged. |
| 10 | The Carbon callback's view starts at the address supplied by the C++ owner. |
| 11 | The view has length three. Carbon checks length before indexing. |
| 12 | All three elements match the values Carbon expects. |
| 13–15 | The callback reports the expected error for the deliberate wrong-address (13), wrong-length (14), and wrong-value (15) cases. |

The mutable array lives throughout Carbon's `Run`. For the read-only case,
inline C++ passes the address of Carbon's `CheckReadOnly` to the library as a
typed function pointer. The library constructs the span over a local const
array, passes the array's address independently, and makes a synchronous call.
Carbon calls the imported `.data()` and `.size()` methods and reads `view[0]`
through `view[2]` against the known sequence `3, 5, 8`. A C++ helper compares
the two pointers for equality. The span and its elements use the public C++
interface throughout.

The C++ owner also makes three calls with one property changed per call. It
passes a second array with identical values and the original expected address,
then a two-element view over the original array, then a different array with
the expected address and length but the last value changed. All arrays live
until the callback returns. Exit code zero covers the valid cases and all
three controls. The synchronous call and the array's scope establish the
lifetime in this example.

## Standard library compatibility

Build both sides with the Carbon toolchain's C++20 headers and ABI. The optional
`--check-gcc-abi` mode also tries the system compiler. On the December 3, 2026
Linux nightly, bundled libc++ and GCC 13's libstdc++ use different symbol names
for these span types. The optional check reports that link error or, when the
library links, runs the same executable checks.
