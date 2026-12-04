# Mixed C++ and Carbon with CMake and Ninja

<!--
Part of the Carbon Language project, under the Apache License v2.0 with LLVM
Exceptions. See /LICENSE for license information.
SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

This Linux/WSL prototype adds one Carbon caller to an ordinary C++ static
library. CMake builds `liblegacy_math.a` with the system C++ compiler, invokes
`carbon compile` for `main.carbon.o`, and links the two with `carbon link`.
The resulting executable prints `42`.

## Prerequisites

-   An x86-64 Linux or WSL environment with CMake 3.20 or newer, Ninja, and a
    system C++ compiler with its linker and archiver.
-   An unpacked Carbon nightly and its system prerequisites. Use `bin/carbon`
    from the unpacked installation. The example was tested with Carbon
    `0.0.0-0.nightly.2026.12.03+94e8bc6`, CMake 3.28.3, Ninja 1.11.1, and
    GCC 13.3.0 on WSL.

[Carbon getting started](https://docs.carbon-lang.dev/#getting-started)

## Build and test

Run this from the `examples/interop/cpp/cmake` directory in Linux or WSL.

```sh
CARBON=/path/to/unpacked/toolchain/bin/carbon
build_dir=$(mktemp -d)
cmake -S . -B "$build_dir" -G Ninja -DCARBON_EXECUTABLE="$CARBON"
cmake --build "$build_dir" --verbose
ctest --test-dir "$build_dir" --output-on-failure
"$build_dir/carbon_demo"
```

`mixed_output` checks that the program exits successfully and prints exactly
`42` followed by a newline.

## Verify an incremental rebuild

```sh
bash verify-incremental.sh "$CARBON"
```

The script works on an isolated copy and prints the directory containing its
logs. The original source is unchanged.

| Step | Verified result |
| --- | --- |
| Clean build | Ninja compiles the C++ library and Carbon object separately, then links them. CTest verifies `42`. |
| Repeat the build | Ninja reports `no work to do`. |
| Edit only `carbon_bridge.h` | Changing the inline adjustment from `2` to `3` recompiles the Carbon object and relinks the executable. The C++ archive is unchanged. CTest verifies `43`. |
| Repeat the edited build | Ninja reports `no work to do` again. |

## Dependency tracking

`main.carbon` imports `carbon_bridge.h`, which includes `legacy_math.h`.
The Carbon compile rule lists both headers explicitly in `DEPENDS`. Add any
new headers that affect Carbon compilation to that list. This example does
not discover imported headers through a depfile. CMake tracks the C++
target's includes through the C++ compiler, and the final link has an
explicit dependency on the static library.

The bridge header is consumed only by the Carbon source, which lets the
incremental test verify that a header edit updates the Carbon caller without
rebuilding the C++ library. This sample demonstrates one workflow for the 0.1
evaluation milestone. It is not a general CMake integration for Carbon.

[Carbon separate compilation](https://docs.carbon-lang.dev/proposals/p006333-cli-and-separate-compilation.html)
·
[CMake custom build rules](https://cmake.org/cmake/help/latest/command/add_custom_command.html)
·
[Carbon 0.1 milestone](https://docs.carbon-lang.dev/docs/project/milestones.html#milestone-01-a-minimum-viable-product-mvp-for-evaluation)
