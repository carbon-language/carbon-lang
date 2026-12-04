# A first Carbon and C++ program

<!--
Part of the Carbon Language project, under the Apache License v2.0 with LLVM
Exceptions. See /LICENSE for license information.
SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

The [round-trip example](/examples/interop/cpp/round_trip.carbon) starts in
Carbon, calls a C++ function, and calls back into Carbon. It uses a single
source file with an inline C++ block so you can try both directions without
setting up a separate C++ build.

## Build and run

These steps use the experimental nightly toolchain on Linux or WSL. Follow
[Getting started](https://docs.carbon-lang.dev/#getting-started) to unpack the
toolchain and install its system linking prerequisites. From the repository
root, set `CARBON` to the absolute path of `bin/carbon` in the unpacked
toolchain:

```sh
CARBON=/path/to/unpacked/toolchain/bin/carbon
output_dir=$(mktemp -d)

"$CARBON" compile --output="$output_dir/round_trip.o" \
  examples/interop/cpp/round_trip.carbon
"$CARBON" link --output="$output_dir/round_trip" "$output_dir/round_trip.o"
"$output_dir/round_trip"
```

The program prints `42`. If you have a configured source checkout, you can
also build and run the same example with Bazelisk:

```sh
bazelisk run //examples/interop/cpp:round_trip
```

## Follow the call

1.  `Run` is the Carbon entry point. It passes `20` to the C++ function
    `DoubleAfterIncrement` through the `Cpp` package.
2.  Inside the inline C++ block, `Carbon::Increment` calls the Carbon function
    `Increment`, which returns `21`.
3.  C++ doubles the result and returns `42` to Carbon. `Core.Print` displays it.

For examples of importing C and C++ headers, see
[Hello world with C++ APIs](/examples/interop/cpp/hello_world.carbon). For
details on how declarations and types cross the language boundary, see the
[interoperability design](https://docs.carbon-lang.dev/docs/design/interoperability/).
