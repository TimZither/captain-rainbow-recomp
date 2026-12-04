add_executable(cr-player
    src/main.cpp
)

target_link_libraries(cr-player PRIVATE cr-game-recompiled cr-runtime)
target_compile_features(cr-player PRIVATE cxx_std_20)

if(MINGW)
    target_link_options(cr-player PRIVATE -static-libgcc -static-libstdc++ -Wl,-Bstatic -lwinpthread -Wl,-Bdynamic)
endif()

if(CR_PLATFORM_PS3)
    set_target_properties(cr-player PROPERTIES SUFFIX ".elf")
    find_program(CR_SPRXLINKER_EXECUTABLE NAMES sprxlinker HINTS "${PS3DEV}/bin" "$ENV{PS3DEV}/bin")
    find_program(CR_MAKE_SELF_EXECUTABLE NAMES make_self HINTS "${PS3DEV}/bin" "$ENV{PS3DEV}/bin")
    if(CR_SPRXLINKER_EXECUTABLE AND CR_MAKE_SELF_EXECUTABLE)
        add_custom_command(TARGET cr-player POST_BUILD
            COMMAND "${CR_SPRXLINKER_EXECUTABLE}" "$<TARGET_FILE:cr-player>"
            COMMAND "${CR_MAKE_SELF_EXECUTABLE}" "$<TARGET_FILE:cr-player>" "${CMAKE_CURRENT_BINARY_DIR}/EBOOT.BIN"
            COMMENT "[cr-player] Linking PS3 SPRX stubs and packaging EBOOT.BIN"
            VERBATIM
        )
    else()
        message(STATUS "[cr-player] sprxlinker/make_self not found; skipping automatic EBOOT.BIN packaging")
    endif()
endif()
