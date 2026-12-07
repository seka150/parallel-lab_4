import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_SIZES = [128, 256, 512, 1024, 1536]
RESULT_FILE = ROOT / "cuda_results.csv"
CPU_PATTERN = re.compile(r"CPU time:\s*([\d.]+)\s*ms")
ROW_PATTERN = re.compile(
    r"(\d+)x\1\s+"
    r"(\d+)x(\d+)\s+"
    r"([\d.]+)\s+"
    r"([\d.]+)\s+"
    r"([\d.]+)x\s+"
    r"(yes|no)"
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark CUDA matrix multiplication."
    )
    parser.add_argument(
        "executable",
        nargs="?",
        default=str(ROOT / "build" / "matrix_cuda"),
        help="path to compiled matrix_cuda executable",
    )
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=DEFAULT_SIZES,
        help="matrix sizes to test",
    )
    args = parser.parse_args()

    executable = Path(args.executable).expanduser()
    if not executable.is_absolute():
        executable = (Path.cwd() / executable).resolve()
    if not executable.is_file():
        print(f"Error: executable not found: {executable}")
        return 1
    if any(size <= 0 for size in args.sizes):
        parser.error("all matrix sizes must be positive")

    results = []
    for size in args.sizes:
        print(f"\nMatrix size: {size}x{size}")
        subprocess.run(
            [sys.executable, str(ROOT / "gen.py"), str(size)],
            cwd=ROOT,
            check=True,
        )
        process = subprocess.run(
            [str(executable)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        print(process.stdout)

        cpu_match = CPU_PATTERN.search(process.stdout)
        if cpu_match is None:
            raise RuntimeError("CPU time was not found in program output")
        cpu_ms = float(cpu_match.group(1))

        matches = ROW_PATTERN.findall(process.stdout)
        if len(matches) != 3:
            raise RuntimeError(
                "Could not parse all three CUDA block configurations"
            )

        for match in matches:
            block_size, grid_x, grid_y = map(int, match[:3])
            kernel_ms = float(match[3])
            total_ms = float(match[4])
            speedup = float(match[5])
            correct = match[6]
            results.append({
                "matrix_size": size,
                "block_size": block_size,
                "grid_x": grid_x,
                "grid_y": grid_y,
                "cpu_ms": cpu_ms,
                "cuda_kernel_ms": kernel_ms,
                "cuda_total_ms": total_ms,
                "speedup": speedup,
                "correct": correct,
            })

    fieldnames = [
        "matrix_size", "block_size", "grid_x", "grid_y", "cpu_ms",
        "cuda_kernel_ms", "cuda_total_ms", "speedup", "correct",
    ]
    with RESULT_FILE.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults saved to {RESULT_FILE.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
