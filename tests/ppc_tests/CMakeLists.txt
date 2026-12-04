add_executable(ppc_tests
    test_ppc_lifter.cpp
)

target_link_libraries(ppc_tests PRIVATE cr-runtime cr-recomp-lib)
target_compile_features(ppc_tests PRIVATE cxx_std_20)

add_test(NAME ppc_tests COMMAND ppc_tests)
