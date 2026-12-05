cmake_minimum_required(VERSION 3.20)
project(slop LANGUAGES CXX)

# Optimised by default: the simulation is the RL bottleneck. Use -DCMAKE_BUILD_TYPE=Debug to debug.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_compile_options(-Wall -Wextra -ffp-contract=off)

# libslop_core.so links the static sim/ai libraries, so everything is position independent.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
# Only symbols marked SLOP_API are exported from shared libraries.
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)

enable_testing()

add_subdirectory(sim)
add_subdirectory(ai)
add_subdirectory(nn)
add_subdirectory(train)
add_subdirectory(render)
add_subdirectory(tools)
add_subdirectory(tests)

