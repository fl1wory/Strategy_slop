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
)

target_compile_definitions(unit_tests PRIVATE
    TEST_DATA_DIR="${CMAKE_SOURCE_DIR}/data"
)

target_link_libraries(unit_tests PRIVATE GTest::gtest GTest::gtest_main sim)
gtest_discover_tests(unit_tests)
