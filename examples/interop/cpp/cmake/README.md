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
-   A Carbon toolchain with `carbon compile --depfile` support and its system
    prerequisites. Check `carbon compile --help` to see if your toolchain
    supports the option.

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
| Edit an unrelated header | Ninja reports `no work to do`. |
| Edit only `carbon_adjustment.h` | Changing the inline adjustment in this transitive header from `2` to `3` recompiles the Carbon object and relinks the executable. The C++ archive is unchanged. CTest verifies `43`. |
| Add a new transitive include | Moving the adjustment into a new `late_adjustment.h` recompiles the Carbon object and relinks. The updated depfile lists the new header. CTest verifies `48`. |
| Edit only `late_adjustment.h` | Ninja rebuilds the Carbon object and relinks without rebuilding the C++ archive. CTest verifies `49`. |
| Repeat each edited build | Ninja reports `no work to do`. |

## Dependency tracking

`main.carbon` imports `carbon_bridge.h`, which includes both
`carbon_adjustment.h` and `legacy_math.h`. The Carbon rule passes
`--depfile=main.carbon.o.d` to `carbon compile`. Carbon emits the Carbon source
and the C++ files used by Clang, including transitive headers, in Make-style
syntax. Carbon atomically replaces the previous depfile after a successful
write. CMake passes the file to Ninja through `DEPFILE`, so changing the
C++ include graph does not require updating a header list in `CMakeLists.txt`.
The C++ compiler separately tracks the C++ target's includes, and the final link
has an explicit dependency on the static library.

This sample demonstrates one workflow for the 0.1 evaluation milestone. It is
not a general CMake integration for Carbon.

[Carbon separate compilation](https://docs.carbon-lang.dev/proposals/p006333-cli-and-separate-compilation.html)
·
[CMake custom build rules](https://cmake.org/cmake/help/latest/command/add_custom_command.html)
·
[Carbon 0.1 milestone](https://docs.carbon-lang.dev/docs/project/milestones.html#milestone-01-a-minimum-viable-product-mvp-for-evaluation)
