add_executable(gx_diff_tests
    test_gx_diff.cpp
)

target_link_libraries(gx_diff_tests PRIVATE cr-runtime)
target_compile_features(gx_diff_tests PRIVATE cxx_std_20)

add_test(NAME gx_diff_tests COMMAND gx_diff_tests)
