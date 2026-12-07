import csv
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
CSV_FILE = ROOT / "cuda_results.csv"
OUTPUT_FILE = ROOT / "performance_cuda.png"


def main() -> int:
    if not CSV_FILE.is_file():
        print("Error: cuda_results.csv not found. Run experiments.py first.")
        return 1

    with CSV_FILE.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        print("Error: cuda_results.csv is empty")
        return 1

    block_sizes = sorted({int(row["block_size"]) for row in rows})
    figure, axes = plt.subplots(2, 1, figsize=(9, 10), sharex=True)

    for block_size in block_sizes:
        selected = sorted(
            (row for row in rows if int(row["block_size"]) == block_size),
            key=lambda row: int(row["matrix_size"]),
        )
        sizes = [int(row["matrix_size"]) for row in selected]
        kernel_times = [float(row["cuda_kernel_ms"]) for row in selected]
        total_times = [float(row["cuda_total_ms"]) for row in selected]
        label = f"Block {block_size}x{block_size}"
        axes[0].plot(sizes, kernel_times, marker="o", label=label)
        axes[1].plot(sizes, total_times, marker="o", label=label)

    axes[0].set_ylabel("CUDA kernel time (ms)")
    axes[0].set_title("CUDA kernel execution time")
    axes[1].set_xlabel("Matrix size (N x N)")
    axes[1].set_ylabel("CUDA total time (ms)")
    axes[1].set_title("CUDA total time including memory operations")

    for axis in axes:
        axis.grid(True)
        axis.legend()

    figure.tight_layout()
    figure.savefig(OUTPUT_FILE, dpi=150)
    plt.show()
    print(f"Saved {OUTPUT_FILE.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
