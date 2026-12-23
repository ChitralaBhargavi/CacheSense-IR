if(NOT DEFINED CLI OR NOT DEFINED GEMM_BENCHMARK OR
   NOT DEFINED CONV_BENCHMARK OR NOT DEFINED TEST_ROOT)
    message(FATAL_ERROR "CLI integration test requires executable paths and TEST_ROOT.")
endif()

file(REMOVE_RECURSE "${TEST_ROOT}")
file(MAKE_DIRECTORY "${TEST_ROOT}")
set(BASELINE_REPORT "${TEST_ROOT}/baseline.json")
set(CURRENT_REPORT "${TEST_ROOT}/current.json")
set(INCOMPATIBLE_REPORT "${TEST_ROOT}/incompatible.json")
set(INCONCLUSIVE_REPORT "${TEST_ROOT}/inconclusive.json")
set(WARNING_REPORT "${TEST_ROOT}/warning.json")
set(STORE "${TEST_ROOT}/baselines.json")

set(BASELINE_JSON
    "{\"benchmark\":\"gemm_fp64\",\"metadata\":{\"os\":\"TestOS\",\"architecture\":\"x86_64\",\"cpu\":\"Test CPU\",\"compiler\":\"Test compiler\",\"build_type\":\"Release\"},\"records\":[{\"m\":2,\"k\":3,\"n\":4,\"kernel\":\"Naive\",\"block_size\":null,\"repetition_count\":5,\"latency_ms\":{\"median\":1.0,\"minimum\":0.9,\"mean\":1.0,\"maximum\":1.1,\"standard_deviation\":0.01},\"correctness\":\"PASS\",\"hardware_counters\":{\"provider\":\"none\",\"status\":\"not_requested\"}}]}")
file(WRITE "${BASELINE_REPORT}" "${BASELINE_JSON}")

function(run_cli_compare expected_status input report label)
    execute_process(
        COMMAND "${CLI}" baseline compare
            --input "${input}"
            --baseline ci-test
            --store "${STORE}"
            --json "${report}"
            --csv "${report}.csv"
        RESULT_VARIABLE result
        OUTPUT_VARIABLE output
        ERROR_VARIABLE error
    )
    if(NOT "${result}" STREQUAL "${expected_status}")
        message(FATAL_ERROR
            "${label}: expected exit ${expected_status}, got ${result}.\n"
            "stdout:\n${output}\nstderr:\n${error}")
    endif()
endfunction()

execute_process(
    COMMAND "${GEMM_BENCHMARK}"
        --sizes 8 --warmups 0 --repetitions 3 --blocks 16
        --json "${TEST_ROOT}/gemm.json"
        --csv "${TEST_ROOT}/gemm.csv"
    RESULT_VARIABLE result
    OUTPUT_VARIABLE output
    ERROR_VARIABLE error
)
if(NOT "${result}" STREQUAL "0")
    message(FATAL_ERROR
        "CI GEMM benchmark command failed with ${result}.\n"
        "stdout:\n${output}\nstderr:\n${error}")
endif()
if(NOT EXISTS "${TEST_ROOT}/gemm.json" OR
   NOT EXISTS "${TEST_ROOT}/gemm.csv")
    message(FATAL_ERROR "CI GEMM benchmark did not produce both reports.")
endif()

execute_process(
    COMMAND "${CONV_BENCHMARK}"
        --warmups 0 --iterations 3 --tile-size 16
        --output-dir "${TEST_ROOT}/conv2d"
        --workloads s16_c3x8_k1x1_valid_s1
    RESULT_VARIABLE result
    OUTPUT_VARIABLE output
    ERROR_VARIABLE error
)
if(NOT "${result}" STREQUAL "0")
    message(FATAL_ERROR
        "CI Conv2D benchmark command failed with ${result}.\n"
        "stdout:\n${output}\nstderr:\n${error}")
endif()
if(NOT EXISTS "${TEST_ROOT}/conv2d/convolution_benchmark.json" OR
   NOT EXISTS "${TEST_ROOT}/conv2d/convolution_benchmark.csv")
    message(FATAL_ERROR "CI Conv2D benchmark did not produce both reports.")
endif()

execute_process(
    COMMAND "${CLI}" baseline save
        --input "${BASELINE_REPORT}"
        --name ci-test
        --store "${STORE}"
    RESULT_VARIABLE result
    OUTPUT_VARIABLE output
    ERROR_VARIABLE error
)
if(NOT "${result}" STREQUAL "0")
    message(FATAL_ERROR
        "CI baseline-save command failed with ${result}.\n"
        "stdout:\n${output}\nstderr:\n${error}")
endif()

execute_process(
    COMMAND "${CLI}" baseline compare
        --input "${BASELINE_REPORT}"
        --baseline missing-baseline
        --store "${STORE}"
        --json "${TEST_ROOT}/missing.json"
        --csv "${TEST_ROOT}/missing.csv"
    RESULT_VARIABLE result
    OUTPUT_VARIABLE output
    ERROR_VARIABLE error
)
if(NOT "${result}" STREQUAL "1" OR
   NOT "${error}" MATCHES "Baseline not found")
    message(FATAL_ERROR
        "Missing baseline must report an input error (exit 1).\n"
        "exit=${result}\nstdout:\n${output}\nstderr:\n${error}")
endif()

set(CURRENT_JSON
    "{\"benchmark\":\"gemm_fp64\",\"metadata\":{\"os\":\"TestOS\",\"architecture\":\"x86_64\",\"cpu\":\"Test CPU\",\"compiler\":\"Test compiler\",\"build_type\":\"Release\"},\"records\":[{\"m\":2,\"k\":3,\"n\":4,\"kernel\":\"Naive\",\"block_size\":null,\"repetition_count\":5,\"latency_ms\":{\"median\":1.2,\"minimum\":1.0,\"mean\":1.2,\"maximum\":1.3,\"standard_deviation\":0.01},\"correctness\":\"PASS\",\"hardware_counters\":{\"provider\":\"none\",\"status\":\"not_requested\"}}]}")
file(WRITE "${CURRENT_REPORT}" "${CURRENT_JSON}")
run_cli_compare(2 "${CURRENT_REPORT}" "${TEST_ROOT}/regression.json"
    "confirmed regression")
file(READ "${TEST_ROOT}/regression.json" comparison)
if(NOT comparison MATCHES "\"status\": \"REGRESSION\"")
    message(FATAL_ERROR "Exit 2 did not produce a confirmed REGRESSION report.")
endif()

set(WARNING_JSON
    "{\"benchmark\":\"gemm_fp64\",\"metadata\":{\"os\":\"TestOS\",\"architecture\":\"x86_64\",\"cpu\":\"Test CPU\",\"compiler\":\"Test compiler\",\"build_type\":\"Release\"},\"records\":[{\"m\":2,\"k\":3,\"n\":4,\"kernel\":\"Naive\",\"block_size\":null,\"repetition_count\":5,\"latency_ms\":{\"median\":1.06,\"minimum\":1.0,\"mean\":1.06,\"maximum\":1.1,\"standard_deviation\":0.01},\"correctness\":\"PASS\",\"hardware_counters\":{\"provider\":\"none\",\"status\":\"not_requested\"}}]}")
file(WRITE "${WARNING_REPORT}" "${WARNING_JSON}")
run_cli_compare(0 "${WARNING_REPORT}" "${TEST_ROOT}/warning-comparison.json"
    "warning-level comparison")
file(READ "${TEST_ROOT}/warning-comparison.json" comparison)
if(NOT comparison MATCHES "\"status\": \"WARNING\"")
    message(FATAL_ERROR "Warning comparison was not visible in its report.")
endif()

set(INCONCLUSIVE_JSON
    "{\"benchmark\":\"gemm_fp64\",\"metadata\":{\"os\":\"TestOS\",\"architecture\":\"x86_64\",\"cpu\":\"Test CPU\",\"compiler\":\"Test compiler\",\"build_type\":\"Release\"},\"records\":[{\"m\":2,\"k\":3,\"n\":4,\"kernel\":\"Naive\",\"block_size\":null,\"repetition_count\":5,\"latency_ms\":{\"median\":1.2,\"minimum\":1.0,\"mean\":1.2,\"maximum\":1.4,\"standard_deviation\":0.2},\"correctness\":\"PASS\",\"hardware_counters\":{\"provider\":\"none\",\"status\":\"not_requested\"}}]}")
file(WRITE "${INCONCLUSIVE_REPORT}" "${INCONCLUSIVE_JSON}")
run_cli_compare(0 "${INCONCLUSIVE_REPORT}"
    "${TEST_ROOT}/inconclusive-comparison.json" "inconclusive comparison")
file(READ "${TEST_ROOT}/inconclusive-comparison.json" comparison)
if(NOT comparison MATCHES "\"status\": \"INCONCLUSIVE\"" OR
   comparison MATCHES "\"has_failure\": true")
    message(FATAL_ERROR
        "An unstable result must remain INCONCLUSIVE and not a failure.")
endif()

set(INCOMPATIBLE_JSON
    "{\"benchmark\":\"gemm_fp64\",\"metadata\":{\"os\":\"TestOS\",\"architecture\":\"x86_64\",\"cpu\":\"Different CPU\",\"compiler\":\"Test compiler\",\"build_type\":\"Release\"},\"records\":[{\"m\":2,\"k\":3,\"n\":4,\"kernel\":\"Naive\",\"block_size\":null,\"repetition_count\":5,\"latency_ms\":{\"median\":1.2,\"minimum\":1.0,\"mean\":1.2,\"maximum\":1.3,\"standard_deviation\":0.01},\"correctness\":\"PASS\",\"hardware_counters\":{\"provider\":\"none\",\"status\":\"not_requested\"}}]}")
file(WRITE "${INCOMPATIBLE_REPORT}" "${INCOMPATIBLE_JSON}")
run_cli_compare(3 "${INCOMPATIBLE_REPORT}"
    "${TEST_ROOT}/incompatible-comparison.json" "incompatible environment")
file(READ "${TEST_ROOT}/incompatible-comparison.json" comparison)
if(NOT comparison MATCHES "\"status\": \"INCOMPATIBLE_ENVIRONMENT\"" OR
   comparison MATCHES "\"percentage_change\": [0-9.-]+")
    message(FATAL_ERROR
        "Incompatible environments must not have a latency comparison.")
endif()

message(STATUS
    "CI CLI integration passed: report commands, missing baseline, warning, "
    "inconclusive, confirmed regression, and incompatible environment.")
