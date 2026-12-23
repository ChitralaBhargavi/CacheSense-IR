#include "profiling/convolution_benchmark.h"

#include "convolution.h"
#include "profiling/performance_regression.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <limits>
#include <locale>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace cachesense
{
namespace profiling
{
namespace
{
using FloatTensor = std::vector<float>;
using Clock = std::chrono::steady_clock;

Conv2DParams makeParams(const Conv2DBenchmarkWorkload& workload)
{
    return Conv2DParams{
        Conv2DShape{
            workload.batch,
            workload.inputChannels,
            workload.inputHeight,
            workload.inputWidth,
            workload.outputChannels,
            workload.kernelHeight,
            workload.kernelWidth},
        workload.strideHeight,
        workload.strideWidth,
        workload.paddingHeight,
        workload.paddingWidth};
}

std::size_t checkedProduct(std::size_t left, std::size_t right)
{
    if (right != 0 &&
        left > std::numeric_limits<std::size_t>::max() / right)
    {
        throw std::invalid_argument(
            "Conv2D benchmark workload element count overflows size_t.");
    }
    return left * right;
}

void validateWorkload(const Conv2DBenchmarkWorkload& workload)
{
    if (workload.id.empty())
    {
        throw std::invalid_argument(
            "Conv2D benchmark workload identifier cannot be empty.");
    }
    const Conv2DParams params = makeParams(workload);
    const auto outputSpatial = conv2dOutputSpatialShape(params);
    checkedProduct(
        checkedProduct(
            checkedProduct(workload.batch, workload.outputChannels),
            outputSpatial.first),
        outputSpatial.second);
    checkedProduct(
        checkedProduct(
            checkedProduct(workload.batch, workload.inputChannels),
            workload.inputHeight),
        workload.inputWidth);
    checkedProduct(
        checkedProduct(
            checkedProduct(
                workload.outputChannels, workload.inputChannels),
            workload.kernelHeight),
        workload.kernelWidth);
}

void validateOptions(const Conv2DBenchmarkOptions& options)
{
    if (options.measuredIterations == 0)
    {
        throw std::invalid_argument(
            "Conv2D benchmark iteration count must be greater than zero.");
    }
    if (options.tileSize == 0)
    {
        throw std::invalid_argument(
            "Conv2D benchmark tile size must be greater than zero.");
    }
    if (!std::isfinite(options.absoluteTolerance) ||
        options.absoluteTolerance < 0.0 ||
        !std::isfinite(options.relativeTolerance) ||
        options.relativeTolerance < 0.0)
    {
        throw std::invalid_argument(
            "Conv2D benchmark tolerances must be finite and non-negative.");
    }
}

FloatTensor makeDeterministicTensor(std::size_t count, std::size_t seed)
{
    FloatTensor values(count);
    for (std::size_t index = 0; index < count; ++index)
    {
        const std::size_t residue = (index * 37 + seed * 19) % 101;
        values[index] =
            static_cast<float>(static_cast<int>(residue) - 50) / 50.0F;
    }
    return values;
}

struct CorrectnessResult
{
    double maximumAbsoluteError = 0.0;
    double meanAbsoluteError = 0.0;
    bool passed = true;
};

CorrectnessResult compareOutputs(
    const FloatTensor& reference,
    const FloatTensor& actual,
    std::size_t expectedCount,
    const Conv2DBenchmarkOptions& options)
{
    CorrectnessResult result;
    if (reference.size() != expectedCount ||
        actual.size() != expectedCount ||
        reference.size() != actual.size())
    {
        result.passed = false;
        result.maximumAbsoluteError =
            std::numeric_limits<double>::infinity();
        result.meanAbsoluteError =
            std::numeric_limits<double>::infinity();
        return result;
    }

    long double absoluteErrorSum = 0.0L;
    for (std::size_t index = 0; index < expectedCount; ++index)
    {
        const float expected = reference[index];
        const float value = actual[index];
        if (!std::isfinite(expected) || !std::isfinite(value))
        {
            result.passed = false;
            result.maximumAbsoluteError =
                std::numeric_limits<double>::infinity();
            result.meanAbsoluteError =
                std::numeric_limits<double>::infinity();
            return result;
        }

        const double absoluteError =
            std::fabs(static_cast<double>(value) - expected);
        result.maximumAbsoluteError =
            std::max(result.maximumAbsoluteError, absoluteError);
        absoluteErrorSum += absoluteError;
        const double allowedError =
            options.absoluteTolerance +
            options.relativeTolerance *
                std::fabs(static_cast<double>(expected));
        if (absoluteError > allowedError)
        {
            result.passed = false;
        }
    }
    result.meanAbsoluteError = static_cast<double>(
        absoluteErrorSum / static_cast<long double>(expectedCount));
    return result;
}

void validateMeasuredOutput(
    const FloatTensor& values,
    std::size_t expectedCount,
    const std::string& implementation)
{
    if (values.size() != expectedCount)
    {
        throw std::runtime_error(
            implementation + " returned an unexpected Conv2D output size.");
    }
    if (!std::all_of(
            values.begin(), values.end(),
            [](float value) { return std::isfinite(value); }))
    {
        throw std::runtime_error(
            implementation + " returned a non-finite Conv2D output.");
    }
}

template <typename Function>
std::optional<LatencyStatistics> measure(
    const Conv2DBenchmarkOptions& options,
    std::size_t expectedOutputCount,
    const std::string& implementation,
    HardwareCounterMeasurement& counterMeasurement,
    Function&& function)
{
    volatile float resultSink = 0.0F;
    for (std::size_t iteration = 0;
         iteration < options.warmupIterations;
         ++iteration)
    {
        const FloatTensor output = function();
        validateMeasuredOutput(
            output, expectedOutputCount, implementation);
        if (!output.empty())
        {
            resultSink = output.back();
        }
    }

    std::vector<double> samples;
    samples.reserve(options.measuredIterations);
    auto measureRuns = [&]() {
        for (std::size_t iteration = 0;
             iteration < options.measuredIterations;
             ++iteration)
        {
            const auto start = Clock::now();
            const FloatTensor output = function();
            const auto end = Clock::now();
            validateMeasuredOutput(
                output, expectedOutputCount, implementation);
            if (!output.empty())
            {
                resultSink = output.back();
            }
            samples.push_back(
                std::chrono::duration<double, std::milli>(end - start).count());
        }
    };
    if (options.collectHardwareCounters)
    {
        auto session = createHardwareCounterSession();
        counterMeasurement =
            measureHardwareCounters(*session, measureRuns);
    }
    else
    {
        measureRuns();
    }
    static_cast<void>(resultSink);
    return calculateLatencyStatistics(samples);
}

std::string csvEscape(const std::string& value)
{
    std::string escaped = "\"";
    for (const char character : value)
    {
        if (character == '"')
        {
            escaped += "\"\"";
        }
        else
        {
            escaped += character;
        }
    }
    escaped += '"';
    return escaped;
}

std::string jsonEscape(const std::string& value)
{
    std::ostringstream escaped;
    escaped.imbue(std::locale::classic());
    escaped << '"';
    for (const unsigned char character : value)
    {
        switch (character)
        {
        case '"':
            escaped << "\\\"";
            break;
        case '\\':
            escaped << "\\\\";
            break;
        case '\b':
            escaped << "\\b";
            break;
        case '\f':
            escaped << "\\f";
            break;
        case '\n':
            escaped << "\\n";
            break;
        case '\r':
            escaped << "\\r";
            break;
        case '\t':
            escaped << "\\t";
            break;
        default:
            if (character < 0x20)
            {
                escaped << "\\u" << std::hex << std::setw(4)
                        << std::setfill('0')
                        << static_cast<unsigned int>(character)
                        << std::dec << std::setfill(' ');
            }
            else
            {
                escaped << static_cast<char>(character);
            }
        }
    }
    escaped << '"';
    return escaped.str();
}

void writeNumber(std::ostream& output, double value)
{
    output << std::setprecision(std::numeric_limits<double>::max_digits10)
           << value;
}

void writeOptionalNumber(
    std::ostream& output,
    const std::optional<double>& value)
{
    if (value.has_value() && std::isfinite(*value))
    {
        writeNumber(output, *value);
    }
    else
    {
        output << "null";
    }
}

void writeCounterEventJson(
    std::ostream& output,
    const CounterEventValue& event)
{
    output << "{\"name\": " << jsonEscape(event.name)
           << ", \"unit\": " << jsonEscape(event.unit)
           << ", \"available\": "
           << (event.available ? "true" : "false")
           << ", \"raw_value\": ";
    if (event.rawValue.has_value())
    {
        output << *event.rawValue;
    }
    else
    {
        output << "null";
    }
    output << ", \"scaled_value\": ";
    writeOptionalNumber(output, event.scaledValue);
    output << ", \"time_enabled_ns\": ";
    if (event.timeEnabledNanoseconds.has_value())
    {
        output << *event.timeEnabledNanoseconds;
    }
    else
    {
        output << "null";
    }
    output << ", \"time_running_ns\": ";
    if (event.timeRunningNanoseconds.has_value())
    {
        output << *event.timeRunningNanoseconds;
    }
    else
    {
        output << "null";
    }
    output << ", \"measurement_status\": "
           << jsonEscape(event.status)
           << ", \"error\": " << jsonEscape(event.error) << '}';
}

void writeCounterMeasurementJson(
    std::ostream& output,
    const HardwareCounterMeasurement& measurement)
{
    output << "{\"provider\": " << jsonEscape(measurement.provider)
           << ", \"status\": " << jsonEscape(measurement.status)
           << ", \"ipc\": ";
    writeOptionalNumber(output, measurement.ipc);
    output << ", \"cache_miss_rate\": ";
    writeOptionalNumber(output, measurement.cacheMissRate);
    output << ", \"error\": " << jsonEscape(measurement.error)
           << ", \"events\": [";
    for (std::size_t index = 0; index < measurement.events.size(); ++index)
    {
        output << (index == 0 ? "" : ",");
        writeCounterEventJson(output, measurement.events[index]);
    }
    output << "]}";
}

void writeJsonRecord(
    std::ostream& output,
    const Conv2DBenchmarkRecord& record)
{
    const Conv2DBenchmarkWorkload& workload = record.workload;
    output << "{\"workload_id\": " << jsonEscape(workload.id)
           << ", \"input\": {\"n\": " << workload.batch
           << ", \"cin\": " << workload.inputChannels
           << ", \"hin\": " << workload.inputHeight
           << ", \"win\": " << workload.inputWidth
           << "}, \"output_channels\": " << workload.outputChannels
           << ", \"kernel\": {\"height\": " << workload.kernelHeight
           << ", \"width\": " << workload.kernelWidth
           << "}, \"stride\": {\"height\": " << workload.strideHeight
           << ", \"width\": " << workload.strideWidth
           << "}, \"padding\": {\"height\": " << workload.paddingHeight
           << ", \"width\": " << workload.paddingWidth
           << "}, \"output\": {\"height\": " << record.outputHeight
           << ", \"width\": " << record.outputWidth
           << "}, \"implementation\": "
           << jsonEscape(record.implementation)
           << ", \"warmup_count\": " << record.warmupCount
           << ", \"iteration_count\": " << record.iterationCount
           << ", \"latency_ms\": ";
    if (record.latency.has_value())
    {
        output << "{\"mean\": ";
        writeNumber(output, record.latency->meanMilliseconds);
        output << ", \"median\": ";
        writeNumber(output, record.latency->medianMilliseconds);
        output << ", \"minimum\": ";
        writeNumber(output, record.latency->minimumMilliseconds);
        output << ", \"maximum\": ";
        writeNumber(
            output,
            record.latency->maximumMilliseconds);
        output << ", \"standard_deviation\": ";
        writeNumber(output, record.latency->standardDeviationMilliseconds);
        output << '}';
    }
    else
    {
        output << "null";
    }
    output << ", \"maximum_absolute_error\": ";
    writeOptionalNumber(
        output, std::optional<double>{record.maximumAbsoluteError});
    output << ", \"mean_absolute_error\": ";
    writeOptionalNumber(
        output, std::optional<double>{record.meanAbsoluteError});
    output << ", \"correctness\": "
           << jsonEscape(record.correctnessPassed ? "PASS" : "FAIL")
           << ", \"speedup_vs_reference\": ";
    writeOptionalNumber(output, record.speedupVsReference);
    output << ", \"hardware_counters\": ";
    writeCounterMeasurementJson(output, record.hardwareCounterMeasurement);
    output << '}';
}
}

std::vector<Conv2DBenchmarkWorkload> defaultConv2DBenchmarkWorkloads()
{
    return {
        {"s16_c3x8_k1x1_valid_s1", 1, 3, 16, 16, 8, 1, 1, 1, 1, 0, 0},
        {"s16_c4x8_k3x3_padded_s1", 1, 4, 16, 16, 8, 3, 3, 1, 1, 1, 1},
        {"s16_c4x8_k5x5_valid_s2", 1, 4, 16, 16, 8, 5, 5, 2, 2, 0, 0},
        {"s32_c4x8_k1x1_valid_s2", 1, 4, 32, 32, 8, 1, 1, 2, 2, 0, 0},
        {"s32_c8x16_k3x3_valid_s1", 1, 8, 32, 32, 16, 3, 3, 1, 1, 0, 0},
        {"s32_c8x16_k5x5_padded_s2", 1, 8, 32, 32, 16, 5, 5, 2, 2, 2, 2},
        {"s64_c8x16_k1x1_padded_s1", 1, 8, 64, 64, 16, 1, 1, 1, 1, 1, 1},
        {"s64_c8x16_k3x3_padded_s2", 1, 8, 64, 64, 16, 3, 3, 2, 2, 1, 1},
        {"s64_c8x16_k5x5_valid_s1", 1, 8, 64, 64, 16, 5, 5, 1, 1, 0, 0}};
}

Conv2DBenchmarkReport runConv2DBenchmarks(
    const std::vector<Conv2DBenchmarkWorkload>& workloads,
    const Conv2DBenchmarkOptions& options)
{
    validateOptions(options);
    if (workloads.empty())
    {
        throw std::invalid_argument(
            "At least one Conv2D benchmark workload is required.");
    }
    std::set<std::string> identifiers;
    for (const Conv2DBenchmarkWorkload& workload : workloads)
    {
        validateWorkload(workload);
        if (!identifiers.insert(workload.id).second)
        {
            throw std::invalid_argument(
                "Duplicate Conv2D benchmark workload identifier: " +
                workload.id);
        }
    }

    Conv2DBenchmarkReport report;
    report.options = options;
    if (options.collectHardwareCounters)
    {
        report.counterAvailability = detectHardwareCounters();
    }
    for (std::size_t workloadIndex = 0;
         workloadIndex < workloads.size();
         ++workloadIndex)
    {
        const Conv2DBenchmarkWorkload& workload = workloads[workloadIndex];
        const Conv2DParams params = makeParams(workload);
        const auto outputSpatial = conv2dOutputSpatialShape(params);
        const std::size_t inputCount = checkedProduct(
            checkedProduct(
                checkedProduct(workload.batch, workload.inputChannels),
                workload.inputHeight),
            workload.inputWidth);
        const std::size_t weightCount = checkedProduct(
            checkedProduct(
                checkedProduct(
                    workload.outputChannels, workload.inputChannels),
                workload.kernelHeight),
            workload.kernelWidth);
        const std::size_t outputCount = checkedProduct(
            checkedProduct(
                checkedProduct(
                    workload.batch, workload.outputChannels),
                outputSpatial.first),
            outputSpatial.second);
        const FloatTensor input =
            makeDeterministicTensor(inputCount, 3 + workloadIndex);
        const FloatTensor weights =
            makeDeterministicTensor(weightCount, 17 + workloadIndex);
        const FloatTensor bias = makeDeterministicTensor(
            workload.outputChannels, 29 + workloadIndex);
        const FloatTensor reference =
            conv2d_fp32_naive(input, weights, bias, params);
        const FloatTensor blocked = conv2d_fp32_blocked(
            input, weights, bias, params, options.tileSize);
        const CorrectnessResult comparison = compareOutputs(
            reference, blocked, outputCount, options);
        const bool referenceValid =
            reference.size() == outputCount &&
            std::all_of(reference.begin(), reference.end(),
                        [](float value) { return std::isfinite(value); });
        const bool blockedValid =
            blocked.size() == outputCount &&
            std::all_of(blocked.begin(), blocked.end(),
                        [](float value) { return std::isfinite(value); });
        const bool correctnessPassed =
            referenceValid && blockedValid && comparison.passed;

        std::optional<LatencyStatistics> referenceLatency;
        std::optional<LatencyStatistics> blockedLatency;
        std::optional<double> referenceSpeedup;
        std::optional<double> blockedSpeedup;
        HardwareCounterMeasurement referenceCounters;
        HardwareCounterMeasurement blockedCounters;
        if (correctnessPassed)
        {
            referenceLatency = measure(
                options, outputCount, "Reference", referenceCounters, [&] {
                    return conv2d_fp32_naive(input, weights, bias, params);
                });
            blockedLatency = measure(
                options, outputCount, "Blocked", blockedCounters, [&] {
                    return conv2d_fp32_blocked(
                        input, weights, bias, params, options.tileSize);
                });
            if (referenceLatency->medianMilliseconds > 0.0 &&
                std::isfinite(referenceLatency->medianMilliseconds) &&
                blockedLatency->medianMilliseconds > 0.0 &&
                std::isfinite(blockedLatency->medianMilliseconds))
            {
                referenceSpeedup = 1.0;
                blockedSpeedup = calculateSpeedup(
                    referenceLatency->medianMilliseconds,
                    blockedLatency->medianMilliseconds);
            }
        }
        else if (options.collectHardwareCounters)
        {
            const auto markSkipped = [&report](
                                         HardwareCounterMeasurement& measurement) {
                measurement.provider = report.counterAvailability.provider;
                measurement.status = "skipped_correctness";
                measurement.error =
                    "Counter measurement skipped because correctness failed.";
                measurement.events = report.counterAvailability.events;
                for (CounterEventValue& event : measurement.events)
                {
                    event.available = false;
                    event.status = "skipped_correctness";
                }
            };
            markSkipped(referenceCounters);
            markSkipped(blockedCounters);
        }

        report.records.push_back(Conv2DBenchmarkRecord{
            workload,
            outputSpatial.first,
            outputSpatial.second,
            "Reference",
            options.warmupIterations,
            options.measuredIterations,
            referenceLatency,
            0.0,
            0.0,
            correctnessPassed,
            referenceSpeedup,
            std::move(referenceCounters)});
        report.records.push_back(Conv2DBenchmarkRecord{
            workload,
            outputSpatial.first,
            outputSpatial.second,
            "Blocked",
            options.warmupIterations,
            options.measuredIterations,
            blockedLatency,
            comparison.maximumAbsoluteError,
            comparison.meanAbsoluteError,
            correctnessPassed,
            blockedSpeedup,
            std::move(blockedCounters)});
    }
    return report;
}

std::string serializeConv2DCsv(const Conv2DBenchmarkReport& report)
{
    std::ostringstream output;
    output.imbue(std::locale::classic());
    output << "workload_id,n,cin,hin,win,cout,kh,kw,stride_height,"
              "stride_width,padding_height,padding_width,output_height,"
              "output_width,implementation,warmup_count,iteration_count,"
              "mean_ms,median_ms,minimum_ms,maximum_ms,"
              "standard_deviation_ms,maximum_absolute_error,"
              "mean_absolute_error,correctness,speedup_vs_reference,"
              "counter_provider,counter_event,event_available,"
              "raw_counter_value,scaled_counter_value,"
              "counter_measurement_status,ipc,cache_miss_rate,"
              "counter_error\n";
    for (const Conv2DBenchmarkRecord& record : report.records)
    {
        const Conv2DBenchmarkWorkload& workload = record.workload;
        const auto writeRowPrefix = [&]() {
            output << csvEscape(workload.id) << ',' << workload.batch << ','
                   << workload.inputChannels << ',' << workload.inputHeight
                   << ',' << workload.inputWidth << ','
                   << workload.outputChannels << ',' << workload.kernelHeight
                   << ',' << workload.kernelWidth << ','
                   << workload.strideHeight << ',' << workload.strideWidth
                   << ',' << workload.paddingHeight << ','
                   << workload.paddingWidth << ',' << record.outputHeight
                   << ',' << record.outputWidth << ','
                   << csvEscape(record.implementation) << ','
                   << record.warmupCount << ',' << record.iterationCount << ',';
            if (record.latency.has_value())
            {
                writeNumber(output, record.latency->meanMilliseconds);
                output << ',';
                writeNumber(output, record.latency->medianMilliseconds);
                output << ',';
                writeNumber(output, record.latency->minimumMilliseconds);
                output << ',';
                writeNumber(output, record.latency->maximumMilliseconds);
                output << ',';
                writeNumber(
                    output,
                    record.latency->standardDeviationMilliseconds);
            }
            else
            {
                output << ",,,,";
            }
            output << ',';
            if (std::isfinite(record.maximumAbsoluteError))
            {
                writeNumber(output, record.maximumAbsoluteError);
            }
            output << ',';
            if (std::isfinite(record.meanAbsoluteError))
            {
                writeNumber(output, record.meanAbsoluteError);
            }
            output << ',' << (record.correctnessPassed ? "PASS" : "FAIL")
                   << ',';
            if (record.speedupVsReference.has_value())
            {
                writeNumber(output, *record.speedupVsReference);
            }
            output << ','
                   << csvEscape(record.hardwareCounterMeasurement.provider)
                   << ',';
        };
        const HardwareCounterMeasurement& measurement =
            record.hardwareCounterMeasurement;
        if (measurement.events.empty())
        {
            writeRowPrefix();
            output << ",false,,,"
                   << csvEscape(measurement.status) << ',';
            if (measurement.ipc.has_value())
            {
                writeNumber(output, *measurement.ipc);
            }
            output << ',';
            if (measurement.cacheMissRate.has_value())
            {
                writeNumber(output, *measurement.cacheMissRate);
            }
            output << ',' << csvEscape(measurement.error) << '\n';
        }
        else
        {
            for (const CounterEventValue& event : measurement.events)
            {
                writeRowPrefix();
                output << csvEscape(event.name) << ','
                       << (event.available ? "true" : "false") << ',';
                if (event.rawValue.has_value())
                {
                    output << *event.rawValue;
                }
                output << ',';
                if (event.scaledValue.has_value() &&
                    std::isfinite(*event.scaledValue))
                {
                    writeNumber(output, *event.scaledValue);
                }
                output << ',' << csvEscape(event.status) << ',';
                if (measurement.ipc.has_value())
                {
                    writeNumber(output, *measurement.ipc);
                }
                output << ',';
                if (measurement.cacheMissRate.has_value())
                {
                    writeNumber(output, *measurement.cacheMissRate);
                }
                output << ',' << csvEscape(
                    event.error.empty() ? measurement.error : event.error)
                       << '\n';
            }
        }
    }
    return output.str();
}

std::string serializeConv2DJson(const Conv2DBenchmarkReport& report)
{
    std::ostringstream output;
    output.imbue(std::locale::classic());
    output << "{\n  \"benchmark\": \"conv2d_fp32\",\n  \"metadata\": "
           << serializeSystemMetadataJson(collectSystemMetadata())
           << ",\n  \"options\": {\"warmup_count\": "
           << report.options.warmupIterations
           << ", \"iteration_count\": " << report.options.measuredIterations
           << ", \"tile_size\": " << report.options.tileSize
           << ", \"absolute_tolerance\": ";
    writeNumber(output, report.options.absoluteTolerance);
    output << ", \"relative_tolerance\": ";
    writeNumber(output, report.options.relativeTolerance);
    output << ", \"collect_hardware_counters\": "
           << (report.options.collectHardwareCounters ? "true" : "false")
           << "},\n  \"hardware_counters\": {\"provider\": "
           << jsonEscape(report.counterAvailability.provider)
           << ", \"available\": "
           << (report.counterAvailability.available ? "true" : "false")
           << ", \"status\": "
           << jsonEscape(report.counterAvailability.status)
           << ", \"error\": "
           << jsonEscape(report.counterAvailability.error)
           << ", \"events\": [";
    for (std::size_t index = 0;
         index < report.counterAvailability.events.size();
         ++index)
    {
        output << (index == 0 ? "" : ",");
        writeCounterEventJson(
            output, report.counterAvailability.events[index]);
    }
    output << "]},\n  \"records\": [";
    for (std::size_t index = 0; index < report.records.size(); ++index)
    {
        output << (index == 0 ? "\n    " : ",\n    ");
        writeJsonRecord(output, report.records[index]);
    }
    if (!report.records.empty())
    {
        output << '\n';
    }
    output << "  ]\n}\n";
    return output.str();
}
}
}
