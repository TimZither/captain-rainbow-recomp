add_library(cr-recomp-lib STATIC
    src/dol.cpp
    src/analyzer.cpp
    src/lifter.cpp
)

target_include_directories(cr-recomp-lib
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

target_compile_features(cr-recomp-lib PUBLIC cxx_std_20)

add_executable(cr-recomp
    src/main.cpp
)

target_link_libraries(cr-recomp PRIVATE cr-recomp-lib)
target_compile_features(cr-recomp PRIVATE cxx_std_20)

if(MINGW)
    target_link_options(cr-recomp PRIVATE -static-libgcc -static-libstdc++ -Wl,-Bstatic -lwinpthread -Wl,-Bdynamic)
endif()
