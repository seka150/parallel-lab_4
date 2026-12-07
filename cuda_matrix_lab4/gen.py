import argparse
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate input matrices for CUDA multiplication."
    )
    parser.add_argument("size", type=int, help="matrix dimension N")
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="optional random seed for reproducible matrices",
    )
    args = parser.parse_args()

    if args.size <= 0:
        parser.error("size must be a positive integer")

    rng = np.random.default_rng(args.seed)
    matrix_a = rng.integers(0, 10, size=(args.size, args.size), dtype=np.int32)
    matrix_b = rng.integers(0, 10, size=(args.size, args.size), dtype=np.int32)

    np.savetxt(ROOT / "A.txt", matrix_a, fmt="%d", header=str(args.size), comments="")
    np.savetxt(ROOT / "B.txt", matrix_b, fmt="%d", header=str(args.size), comments="")

    print(f"Generated A.txt and B.txt: {args.size}x{args.size}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
