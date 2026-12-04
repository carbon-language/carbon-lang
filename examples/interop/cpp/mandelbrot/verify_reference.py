#!/usr/bin/env python3
"""Independent reference for the benchmark's fixed-point checksums."""

__copyright__ = """
Part of the Carbon Language project, under the Apache License v2.0 with LLVM
Exceptions. See /LICENSE for license information.
SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""


import argparse
import re
from pathlib import Path

SPEC = re.compile(r"(\d+)x(\d+) cap=(\d+) checksum=(\d+)")
SCALE = 4096


def escape_count(x: int, y: int, cap: int) -> int:
    # The integer values in this workload and intermediate products are all
    # exactly representable in a double. Division by the power-of-two scale is
    # exact, and int() truncates toward zero.
    z = 0j
    for step in range(cap):
        if z.real**2 + z.imag**2 > 4 * SCALE**2:
            return step
        product = z * z
        z = complex(
            int(product.real / SCALE) + x, int(product.imag / SCALE) + y
        )
    return cap


def checksum(width: int, height: int, cap: int) -> int:
    xs = [
        -(2 * SCALE) + column * (3 * SCALE) // (width - 1)
        for column in range(width)
    ]
    ys = [-4608 + row * 9216 // (height - 1) for row in range(height)]
    aggregate = sum(
        (column * (row % 17 + 1) + 1) * escape_count(x, y, cap)
        for row, y in enumerate(ys)
        for column, x in enumerate(xs, 1)
    )
    return aggregate % (2**31 - 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all", action="store_true", help="Check all four tiles"
    )
    args = parser.parse_args()
    lines = (
        (Path(__file__).parent / "testdata" / "checksums.golden")
        .read_text()
        .splitlines()
    )
    for line in lines if args.all else lines[:1]:
        match = SPEC.fullmatch(line)
        if not match:
            raise ValueError(f"Unrecognized expected output: {line}")
        width, height, cap, expected = map(int, match.groups())
        actual = checksum(width, height, cap)
        if actual != expected:
            raise ValueError(
                f"{width}x{height} cap={cap}: expected {expected}, got {actual}"
            )
        print(line, flush=True)


if __name__ == "__main__":
    main()
