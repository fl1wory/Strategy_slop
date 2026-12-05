# slop_replay: replay inspection and determinism verification
add_executable(slop_replay slop_replay.cpp)
target_link_libraries(slop_replay PRIVATE sim)
target_compile_definitions(slop_replay PRIVATE SLOP_DEFAULT_DATA_DIR="${CMAKE_SOURCE_DIR}/data")
