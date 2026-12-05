find_package(GTest REQUIRED)
include(GoogleTest)

add_executable(unit_tests
    test_dummy.cpp
    test_rng.cpp
    test_pool.cpp
    test_config.cpp
    test_map.cpp
    test_building.cpp
    test_conveyor.cpp
    test_production.cpp
    test_simulation.cpp
    test_units.cpp
    test_combat.cpp
    test_match.cpp
    test_agent_env.cpp
    test_replay.cpp
    test_heuristic.cpp
)

target_compile_definitions(unit_tests PRIVATE
    TEST_DATA_DIR="${CMAKE_SOURCE_DIR}/data"
)

target_link_libraries(unit_tests PRIVATE GTest::gtest GTest::gtest_main sim ai)
gtest_discover_tests(unit_tests)

# C ABI tests: only the public header + libslop_core.so
add_executable(c_api_tests test_c_api.cpp)
target_compile_definitions(c_api_tests PRIVATE TEST_DATA_DIR="${CMAKE_SOURCE_DIR}/data")
target_link_libraries(c_api_tests PRIVATE GTest::gtest GTest::gtest_main slop_core)
gtest_discover_tests(c_api_tests)
