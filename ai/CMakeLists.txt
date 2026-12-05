# Agent interface: observations, action masks, action decoding (C++)
add_library(ai STATIC
    src/agent_env.cpp
    src/heuristic_agent.cpp
)
target_include_directories(ai PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(ai PUBLIC sim)

# C API shared library for Python / external runners: libslop_core.so
add_library(slop_core SHARED
    src/c_api.cpp
)
target_include_directories(slop_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(slop_core PRIVATE ai)
