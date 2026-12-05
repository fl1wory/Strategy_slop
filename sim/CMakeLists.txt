add_library(sim STATIC
    src/data_loader.cpp
    src/map.cpp
    src/building.cpp
    src/conveyor.cpp
    src/flow_field.cpp
    src/unit.cpp
    src/combat.cpp
    src/match.cpp
    src/replay.cpp
    src/simulation.cpp
)

target_include_directories(sim PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/third_party
)
