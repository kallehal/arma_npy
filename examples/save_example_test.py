#!/usr/bin/env python3
"""Validate that the .npy files from save_example.cpp round-trip correctly."""

from __future__ import annotations

import pathlib

import numpy as np


def _load_and_check(path: pathlib.Path, expected: np.ndarray) -> None:
    arr = np.load(path)
    np.testing.assert_allclose(arr, expected)
    print(f"{path.name}: shape={arr.shape}, dtype={arr.dtype}")


def main() -> None:
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    expected_real = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float64)
    expected_complex = np.array(
        [
            [1.0 - 1.0j, 2.0 + 0.5j, 3.0 - 0.25j],
            [4.0 + 1.5j, 5.0 - 2.5j, 6.0 + 0.75j],
        ],
        dtype=np.complex128,
    )

    _load_and_check(repo_root / "col_major.npy", expected_real)
    _load_and_check(repo_root / "row_major.npy", expected_real)
    _load_and_check(repo_root / "complex_col_major.npy", expected_complex)
    _load_and_check(repo_root / "complex_row_major.npy", expected_complex)

    print("All .npy files round-trip successfully.")


if __name__ == "__main__":
    main()
