cmake_minimum_required(VERSION 3.24)

project(cuda_matrix_lab LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

add_executable(matrix_cuda main.cu)

# Enable warnings for host C++ compilation.
target_compile_options(matrix_cuda PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>
)

# Let CMake select a suitable CUDA architecture when using a recent version.
set_target_properties(matrix_cuda PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)
