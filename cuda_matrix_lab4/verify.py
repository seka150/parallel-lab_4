"""Verify C.txt against the NumPy product of A.txt and B.txt."""

from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent


def read_matrix(filename: str) -> np.ndarray:
    path = ROOT / filename
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        first_line = file.readline().strip()

    try:
        size = int(first_line)
    except ValueError as error:
        raise ValueError(f"Invalid matrix size in {filename}") from error

    if size <= 0:
        raise ValueError(f"Matrix size in {filename} must be positive")

    matrix = np.loadtxt(path, skiprows=1, dtype=np.int64, ndmin=2)
    if matrix.shape != (size, size):
        raise ValueError(
            f"Wrong dimensions in {filename}: expected {(size, size)}, "
            f"got {matrix.shape}"
        )
    return matrix


def main() -> int:
    matrix_a = read_matrix("A.txt")
    matrix_b = read_matrix("B.txt")
    matrix_c = read_matrix("C.txt")

    if matrix_a.shape != matrix_b.shape:
        raise ValueError("Input matrix dimensions do not match")

    expected = matrix_a @ matrix_b
    if np.array_equal(matrix_c, expected):
        print("OK: matrices match")
        return 0

    print("ERROR: matrices do not match")
    print("Expected result:")
    print(expected)
    print("Actual result:")
    print(matrix_c)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
