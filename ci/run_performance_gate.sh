#!/usr/bin/env bash
set -euo pipefail

if [[ -x build/performance_regression.exe ]]; then
    suffix=".exe"
else
    suffix=""
fi

regression="build/performance_regression${suffix}"
gemm_benchmark="build/profiling_benchmark${suffix}"
conv_benchmark="build/convolution_benchmark${suffix}"
report_root="reports/ci"
mkdir -p "${report_root}"

echo "Running measured GEMM benchmark."
"${gemm_benchmark}" \
    --sizes 32,64 \
    --warmups 3 \
    --repetitions 10 \
    --blocks 16,32,64 \
    --json "${report_root}/gemm.json" \
    --csv "${report_root}/gemm.csv"

echo "Running measured Conv2D benchmark."
"${conv_benchmark}" \
    --warmups 2 \
    --iterations 7 \
    --tile-size 16 \
    --output-dir "${report_root}/conv2d"

if [[ -z "${BASELINE_DIR:-}" ]]; then
    echo "::warning::No reviewed baseline artifact is configured; performance comparison was skipped."
    echo "Set PERFORMANCE_BASELINE_RUN_ID to a reviewed baseline-candidate workflow run."
    exit 0
fi

baseline_gemm="${BASELINE_DIR}/gemm.json"
baseline_conv="${BASELINE_DIR}/conv2d/convolution_benchmark.json"
if [[ ! -f "${baseline_gemm}" || ! -f "${baseline_conv}" ]]; then
    echo "::error::Configured baseline artifact is missing GEMM or Conv2D JSON reports."
    exit 1
fi

store="${report_root}/baseline_store.json"
"${regression}" baseline save \
    --input "${baseline_gemm}" \
    --name "reviewed-gemm" \
    --store "${store}"
"${regression}" baseline save \
    --input "${baseline_conv}" \
    --name "reviewed-conv2d" \
    --store "${store}"

gate_exit=0
compare_report() {
    local name="$1"
    local input="$2"
    local baseline="$3"
    local json_path="$4"
    local csv_path="$5"

    local status=0
    set +e
    "${regression}" baseline compare \
        --input "${input}" \
        --baseline "${baseline}" \
        --store "${store}" \
        --warning-percent 5 \
        --failure-percent 10 \
        --min-samples 5 \
        --max-cv-percent 10 \
        --json "${json_path}" \
        --csv "${csv_path}"
    status=$?
    set -e

    case "${status}" in
        0)
            python -c 'import json,sys; data=json.load(open(sys.argv[1], encoding="utf-8")); [print(item["status"] + ": " + item["workload"] + " / " + item["implementation"]) for item in data["comparisons"] if item["status"] in ("WARNING", "INCONCLUSIVE")]' "${json_path}"
            ;;
        2)
            echo "::error::Confirmed performance regression in ${name} (exit 2)."
            gate_exit=2
            ;;
        3)
            echo "::error::${name} baseline is incompatible or comparison is incomplete (exit 3); no cross-environment timing was accepted."
            if [[ "${gate_exit}" -eq 0 ]]; then
                gate_exit=3
            fi
            ;;
        *)
            echo "::error::${name} comparison failed with CLI exit ${status}."
            if [[ "${gate_exit}" -eq 0 ]]; then
                gate_exit=1
            fi
            ;;
    esac
}

compare_report \
    "GEMM" \
    "${report_root}/gemm.json" \
    "reviewed-gemm" \
    "${report_root}/gemm_regression.json" \
    "${report_root}/gemm_regression.csv"
compare_report \
    "Conv2D" \
    "${report_root}/conv2d/convolution_benchmark.json" \
    "reviewed-conv2d" \
    "${report_root}/conv2d_regression.json" \
    "${report_root}/conv2d_regression.csv"

exit "${gate_exit}"
