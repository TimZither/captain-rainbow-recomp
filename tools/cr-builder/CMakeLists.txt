add_executable(cr-builder
    src/main.cpp
)

target_compile_definitions(cr-builder PRIVATE
    CR_DEFAULT_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
    CR_DEFAULT_BUILD_DIR="${CMAKE_BINARY_DIR}"
    CR_DEFAULT_C_COMPILER="${CMAKE_C_COMPILER}"
    CR_DEFAULT_CXX_COMPILER="${CMAKE_CXX_COMPILER}"
)

target_compile_features(cr-builder PRIVATE cxx_std_20)

if(MINGW)
    target_link_options(cr-builder PRIVATE -static-libgcc -static-libstdc++ -Wl,-Bstatic -lwinpthread -Wl,-Bdynamic)
endif()
