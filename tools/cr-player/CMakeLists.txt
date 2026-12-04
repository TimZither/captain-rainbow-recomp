add_executable(cr-player
    src/main.cpp
)

target_link_libraries(cr-player PRIVATE cr-game-recompiled cr-runtime)
target_compile_features(cr-player PRIVATE cxx_std_20)

if(MINGW)
    target_link_options(cr-player PRIVATE -static-libgcc -static-libstdc++ -Wl,-Bstatic -lwinpthread -Wl,-Bdynamic)
endif()
