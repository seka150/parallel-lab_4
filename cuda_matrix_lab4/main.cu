#include <cuda_runtime.h>

#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using Matrix = std::vector<int>;
using ResultMatrix = std::vector<long long>;

constexpr int REPEATS = 20;
constexpr int BLOCK_SIZES[] = {8, 16, 32};

void check_cuda(cudaError_t error, const char* message)
{
    if (error != cudaSuccess)
    {
        throw std::runtime_error(
            std::string(message) + ": " + cudaGetErrorString(error)
        );
    }
}

Matrix read_matrix(const std::string& filename, int& n)
{
    std::ifstream input(filename);
    if (!input)
    {
        throw std::runtime_error("Cannot open file: " + filename);
    }
    if (!(input >> n) || n <= 0)
    {
        throw std::runtime_error("Invalid matrix size in " + filename);
    }

    const std::size_t count = static_cast<std::size_t>(n) * n;
    Matrix matrix(count);
    for (std::size_t i = 0; i < count; ++i)
    {
        if (!(input >> matrix[i]))
        {
            throw std::runtime_error(
                "Not enough or invalid matrix elements in " + filename
            );
        }
    }
    return matrix;
}

ResultMatrix multiply_cpu(const Matrix& A, const Matrix& B, int n)
{
    const std::size_t count = static_cast<std::size_t>(n) * n;
    ResultMatrix C(count, 0);

    for (int row = 0; row < n; ++row)
    {
        for (int k = 0; k < n; ++k)
        {
            const long long value =
                A[static_cast<std::size_t>(row) * n + k];
            for (int col = 0; col < n; ++col)
            {
                C[static_cast<std::size_t>(row) * n + col] +=
                    value * B[static_cast<std::size_t>(k) * n + col];
            }
        }
    }
    return C;
}

__global__ void multiply_kernel(
    const int* A,
    const int* B,
    long long* C,
    int n
)
{
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < n && col < n)
    {
        long long sum = 0;
        for (int k = 0; k < n; ++k)
        {
            sum += static_cast<long long>(A[row * n + k]) *
                   B[k * n + col];
        }
        C[row * n + col] = sum;
    }
}

struct ExperimentResult
{
    int block_size;
    int grid_x;
    int grid_y;
    double kernel_ms;
    double total_ms;
    bool correct;
    ResultMatrix matrix;
};

ExperimentResult run_cuda(
    const Matrix& A,
    const Matrix& B,
    const ResultMatrix& reference,
    int n,
    int block_size
)
{
    const std::size_t element_count = static_cast<std::size_t>(n) * n;
    const std::size_t matrix_bytes = element_count * sizeof(int);
    const std::size_t result_bytes = element_count * sizeof(long long);

    int* device_A = nullptr;
    int* device_B = nullptr;
    long long* device_C = nullptr;
    cudaEvent_t start_event{};
    cudaEvent_t stop_event{};

    const auto total_start = std::chrono::steady_clock::now();
    try
    {
        check_cuda(
            cudaMalloc(reinterpret_cast<void**>(&device_A), matrix_bytes),
            "cudaMalloc A failed"
        );
        check_cuda(
            cudaMalloc(reinterpret_cast<void**>(&device_B), matrix_bytes),
            "cudaMalloc B failed"
        );
        check_cuda(
            cudaMalloc(reinterpret_cast<void**>(&device_C), result_bytes),
            "cudaMalloc C failed"
        );

        check_cuda(
            cudaMemcpy(device_A, A.data(), matrix_bytes, cudaMemcpyHostToDevice),
            "Copy A to GPU failed"
        );
        check_cuda(
            cudaMemcpy(device_B, B.data(), matrix_bytes, cudaMemcpyHostToDevice),
            "Copy B to GPU failed"
        );

        const dim3 block(block_size, block_size);
        const dim3 grid(
            (n + block_size - 1) / block_size,
            (n + block_size - 1) / block_size
        );

        // Warm-up launch is excluded from the measured kernel time.
        multiply_kernel<<<grid, block>>>(device_A, device_B, device_C, n);
        check_cuda(cudaGetLastError(), "Warm-up kernel launch failed");
        check_cuda(cudaDeviceSynchronize(), "Warm-up synchronization failed");

        check_cuda(cudaEventCreate(&start_event), "Create start event failed");
        check_cuda(cudaEventCreate(&stop_event), "Create stop event failed");
        check_cuda(cudaEventRecord(start_event), "Record start event failed");

        for (int repeat = 0; repeat < REPEATS; ++repeat)
        {
            multiply_kernel<<<grid, block>>>(
                device_A, device_B, device_C, n
            );
        }

        check_cuda(cudaGetLastError(), "CUDA kernel launch failed");
        check_cuda(cudaEventRecord(stop_event), "Record stop event failed");
        check_cuda(cudaEventSynchronize(stop_event), "Synchronize stop event failed");

        float elapsed_ms = 0.0F;
        check_cuda(
            cudaEventElapsedTime(&elapsed_ms, start_event, stop_event),
            "Measure CUDA kernel time failed"
        );

        ResultMatrix result(element_count);
        check_cuda(
            cudaMemcpy(
                result.data(), device_C, result_bytes, cudaMemcpyDeviceToHost
            ),
            "Copy result from GPU failed"
        );

        const auto total_finish = std::chrono::steady_clock::now();
        const double total_ms =
            std::chrono::duration<double, std::milli>(
                total_finish - total_start
            ).count();
        const bool correct = (result == reference);

        cudaEventDestroy(start_event);
        cudaEventDestroy(stop_event);
        cudaFree(device_A);
        cudaFree(device_B);
        cudaFree(device_C);

        return {
            block_size,
            static_cast<int>(grid.x),
            static_cast<int>(grid.y),
            static_cast<double>(elapsed_ms) / REPEATS,
            total_ms,
            correct,
            std::move(result)
        };
    }
    catch (...)
    {
        if (start_event != nullptr)
        {
            cudaEventDestroy(start_event);
        }
        if (stop_event != nullptr)
        {
            cudaEventDestroy(stop_event);
        }
        if (device_A != nullptr)
        {
            cudaFree(device_A);
        }
        if (device_B != nullptr)
        {
            cudaFree(device_B);
        }
        if (device_C != nullptr)
        {
            cudaFree(device_C);
        }
        throw;
    }
}

void save_result(const ResultMatrix& C, int n)
{
    std::ofstream output("C.txt");
    if (!output)
    {
        throw std::runtime_error("Cannot create C.txt");
    }

    output << n << '\n';
    for (int row = 0; row < n; ++row)
    {
        for (int col = 0; col < n; ++col)
        {
            output << C[static_cast<std::size_t>(row) * n + col] << ' ';
        }
        output << '\n';
    }
}

int main()
{
    try
    {
        int size_A = 0;
        int size_B = 0;
        const Matrix A = read_matrix("A.txt", size_A);
        const Matrix B = read_matrix("B.txt", size_B);
        if (size_A != size_B)
        {
            throw std::runtime_error("Matrix dimensions do not match");
        }
        const int n = size_A;

        int device_count = 0;
        check_cuda(cudaGetDeviceCount(&device_count), "Get CUDA device count failed");
        if (device_count == 0)
        {
            throw std::runtime_error("No NVIDIA CUDA-compatible GPU found");
        }

        cudaDeviceProp properties{};
        check_cuda(
            cudaGetDeviceProperties(&properties, 0),
            "Get CUDA device properties failed"
        );

        std::cout << "GPU: " << properties.name << '\n';
        std::cout << "Matrix size: " << n << 'x' << n << '\n';
        std::cout << "Repeats: " << REPEATS << "\n\n";

        const auto cpu_start = std::chrono::steady_clock::now();
        const ResultMatrix reference = multiply_cpu(A, B, n);
        const auto cpu_finish = std::chrono::steady_clock::now();
        const double cpu_ms =
            std::chrono::duration<double, std::milli>(
                cpu_finish - cpu_start
            ).count();

        std::cout << std::fixed << std::setprecision(4);
        std::cout << "CPU time: " << cpu_ms << " ms\n\n";
        std::cout
            << "Block\tGrid\tKernel(ms)\tTotal(ms)\tSpeedup\tCorrect\n";

        bool all_correct = true;
        ResultMatrix final_result;
        for (const int block_size : BLOCK_SIZES)
        {
            const ExperimentResult result = run_cuda(
                A, B, reference, n, block_size
            );
            const double speedup = result.kernel_ms > 0.0
                ? cpu_ms / result.kernel_ms
                : 0.0;

            std::cout
                << block_size << 'x' << block_size << '\t'
                << result.grid_x << 'x' << result.grid_y << '\t'
                << result.kernel_ms << '\t'
                << result.total_ms << '\t'
                << speedup << "x\t"
                << (result.correct ? "yes" : "no") << '\n';

            all_correct = all_correct && result.correct;
            if (result.correct)
            {
                final_result = result.matrix;
            }
        }

        if (!all_correct)
        {
            throw std::runtime_error(
                "CUDA result differs from the CPU reference result"
            );
        }

        save_result(final_result, n);
        std::cout << "\nVerification: PASSED\n";
        std::cout << "Result saved to C.txt\n";
    }
    catch (const std::exception& error)
    {
        std::cerr << "Error: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
