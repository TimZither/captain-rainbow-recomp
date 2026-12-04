add_executable(cr-player
    src/main.cpp
)

target_link_libraries(cr-player PRIVATE cr-game-recompiled cr-runtime)
target_compile_features(cr-player PRIVATE cxx_std_20)
