cmake_minimum_required(VERSION 3.18)
project(flybrain CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(FLYBRAIN_OPENMP "Use OpenMP for the neuron update" ON)

find_package(Python COMPONENTS Interpreter Development REQUIRED)
execute_process(COMMAND "${Python_EXECUTABLE}" -c "import pybind11; print(pybind11.get_cmake_dir())"
                OUTPUT_VARIABLE pybind11_DIR OUTPUT_STRIP_TRAILING_WHITESPACE)
find_package(pybind11 CONFIG REQUIRED)

# AVX2 kernels on x86-64 and NEON kernels on 64-bit ARM (the Pi 5), each ON by
# default. With -DFLYBRAIN_AVX2=OFF or -DFLYBRAIN_NEON=OFF the slower portable
# loops are used; the results are the same.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64|amd64")
  set(FLYBRAIN_X86 ON)
else()
  set(FLYBRAIN_X86 OFF)
endif()
option(FLYBRAIN_AVX2 "Use AVX2 kernels (x86-64 CPUs from ~2013 on)" ${FLYBRAIN_X86})
option(FLYBRAIN_NEON "Use NEON kernels (64-bit ARM CPUs)" ON)

if(MSVC)
  set(FLYBRAIN_OPT /O2 /fp:precise /fp:contract-)
  if(FLYBRAIN_AVX2)
    list(APPEND FLYBRAIN_OPT /arch:AVX2)
  endif()
else()
  # -ffp-contract=off: no fused multiply-add, so results match the PC build
  set(FLYBRAIN_OPT -O3 -ffp-contract=off)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    set(FLYBRAIN_CPU "cortex-a76" CACHE STRING "-mcpu for ARM builds (Pi 5 = cortex-a76)")
    list(APPEND FLYBRAIN_OPT -mcpu=${FLYBRAIN_CPU})
  elseif(FLYBRAIN_AVX2)
    list(APPEND FLYBRAIN_OPT -mavx2)
  endif()
endif()
message(STATUS "flybrain: AVX2 kernels ${FLYBRAIN_AVX2}, flags ${FLYBRAIN_OPT}")

if(FLYBRAIN_OPENMP)
  find_package(OpenMP)
endif()

# flybrain = float32 state (fast), flybrain64 = float64 state (spike-exact tests)
foreach(variant flybrain flybrain64)
  pybind11_add_module(${variant} src/bindings.cpp src/brain.cpp)
  target_compile_definitions(${variant} PRIVATE FLYBRAIN_MODULE=${variant})
  if(variant STREQUAL "flybrain64")
    target_compile_definitions(${variant} PRIVATE FLYBRAIN_DOUBLE)
  endif()
  target_compile_options(${variant} PRIVATE ${FLYBRAIN_OPT})
  if(NOT FLYBRAIN_NEON)
    target_compile_definitions(${variant} PRIVATE FLYBRAIN_NO_NEON)
  endif()
  if(OpenMP_CXX_FOUND)
    target_link_libraries(${variant} PRIVATE OpenMP::OpenMP_CXX)
  endif()
endforeach()
