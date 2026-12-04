add_executable(cr-builder
    src/main.cpp
)

target_compile_definitions(cr-builder PRIVATE
    CR_DEFAULT_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

target_compile_features(cr-builder PRIVATE cxx_std_20)
