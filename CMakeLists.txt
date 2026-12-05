cmake_minimum_required(VERSION 3.20)
project(slop LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_compile_options(-Wall -Wextra -ffp-contract=off)

enable_testing()

add_subdirectory(sim)
add_subdirectory(ai)
add_subdirectory(nn)
add_subdirectory(train)
add_subdirectory(render)
add_subdirectory(tools)
add_subdirectory(tests)

