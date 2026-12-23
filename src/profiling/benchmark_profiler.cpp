#include "profiling/benchmark_profiler.h"

#include "gemm.h"
#include "profiling/performance_regression.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace cachesense
{
namespace profiling
{
namespace
{
using Matrix = ::Matrix;
using ShapeKey = std::tuple<std::size_t, std::size_t, std::size_t>;
using LongMatrix = std::vector<std::vector<long double>>;

void validateShape(const MatMulShape& shape)
{
    if (shape.m == 0 || shape.k == 0 || shape.n == 0)
    {
        throw std::invalid_argument("GEMM dimensions must all be positive.");
    }

    const std::size_t maximum = std::numeric_limits<std::size_t>::max();
    if (shape.m > maximum / shape.k ||
        shape.k > maximum / shape.n ||
        shape.m > maximum / shape.n)
    {
        throw std::invalid_argument(
            "GEMM dimensions overflow matrix element counts.");
    }
}

Matrix makeInputMatrix(
    std::size_t rows,
    std::size_t columns,
    std::size_t seed)
{
    Matrix matrix(rows, std::vector<double>(columns));
    for (std::size_t row = 0; row < rows; ++row)
    {
        for (std::size_t column = 0; column < columns; ++column)
        {
            const std::size_t value =
                (row * 3 + column * 5 + seed) % 17;
            matrix[row][column] =
                static_cast<double>(static_cast<int>(value) - 8) / 8.0;
        }
    }
    return matrix;
}

LongMatrix calculateReference(const Matrix& a, const Matrix& b)
{
    const std::size_t m = a.size();
    const std::size_t k = a.front().size();
    const std::size_t n = b.front().size();
    LongMatrix reference(m, std::vector<long double>(n, 0.0L));
    for (std::size_t i = 0; i < m; ++i)
    {
        for (std::size_t inner = 0; inner < k; ++inner)
        {
            const long double aValue = a[i][inner];
            for (std::size_t j = 0; j < n; ++j)
            {
                reference[i][j] += aValue * b[inner][j];
            }
        }
    }
    return reference;
}

bool matchesReference(const Matrix& actual, const LongMatrix& reference)
{
    constexpr long double tolerance = 1.0e-9L;
    if (actual.size() != reference.size())
    {
        return false;
    }

    for (std::size_t i = 0; i < actual.size(); ++i)
    {
        if (actual[i].size() != reference[i].size())
        {
            return false;
        }
        for (std::size_t j = 0; j < actual[i].size(); ++j)
        {
            const long double expected = reference[i][j];
            const long double value = actual[i][j];
            const long double allowed =
                tolerance * std::max(1.0L, std::fabs(expected));
            if (!std::isfinite(actual[i][j]) ||
                std::fabs(value - expected) > allowed)
            {
                return false;
            }
        }
    }
    return true;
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
                        << std::setfill('0') << static_cast<unsigned int>(character)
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

void writeRecordPrefix(std::ostream& output, const BenchmarkRecord& record)
{
    output << "\"m\": " << record.shape.m
           << ", \"k\": " << record.shape.k
           << ", \"n\": " << record.shape.n
           << ", \"kernel\": " << jsonEscape(record.kernelName)
           << ", \"block_size\": ";
    if (record.blockSize)
    {
        output << *record.blockSize;
    }
    else
    {
        output << "null";
    }
}

void validateOptions(const BenchmarkOptions& options)
{
    if (options.measuredIterations == 0)
    {
        throw std::invalid_argument(
            "Measured repetition count must be greater than zero.");
    }
    for (const std::size_t blockSize : options.blockSizes)
    {
        if (blockSize == 0)
        {
            throw std::invalid_argument(
                "Blocked GEMM block sizes must be greater than zero.");
        }
    }
}

template <typename Function>
BenchmarkRecord measureConfiguration(
    const MatMulShape& shape,
    const BenchmarkOptions& options,
    const std::string& kernelName,
    std::optional<std::size_t> blockSize,
    const Matrix& a,
    const Matrix& b,
    const LongMatrix& reference,
    bool collectCounters,
    Function&& function)
{
    const Matrix correctnessResult = function(a, b);
    const bool correctnessPassed =
        matchesReference(correctnessResult, reference);

    volatile double resultSink = 0.0;
    for (std::size_t run = 0; run < options.warmupIterations; ++run)
    {
        const Matrix result = function(a, b);
        if (!result.empty() && !result.back().empty())
        {
            resultSink = result.back().back();
        }
    }

    std::vector<double> elapsedMilliseconds;
    elapsedMilliseconds.reserve(options.measuredIterations);
    auto measureRuns = [&]() {
        for (std::size_t run = 0; run < options.measuredIterations; ++run)
        {
            const auto start = std::chrono::steady_clock::now();
            const Matrix result = function(a, b);
            const auto end = std::chrono::steady_clock::now();
            if (!result.empty() && !result.back().empty())
            {
                resultSink = result.back().back();
            }
            elapsedMilliseconds.push_back(
                std::chrono::duration<double, std::milli>(end - start).count());
        }
    };
    HardwareCounterMeasurement counterMeasurement;
    if (collectCounters)
    {
        auto session = createHardwareCounterSession();
        counterMeasurement =
            measureHardwareCounters(*session, measureRuns);
    }
    else
    {
        measureRuns();
    }

    const LatencyStatistics statistics =
        calculateLatencyStatistics(elapsedMilliseconds);
    if (statistics.medianMilliseconds <= 0.0)
    {
        throw std::runtime_error(
            "Measured median duration is not positive; cannot calculate GFLOP/s.");
    }

    const long double estimatedFlops =
        2.0L * static_cast<long double>(shape.m) *
        static_cast<long double>(shape.n) *
        static_cast<long double>(shape.k);
    const long double estimatedGflops =
        estimatedFlops /
        (static_cast<long double>(statistics.medianMilliseconds) * 1.0e6L);
    return BenchmarkRecord{
        shape,
        kernelName,
        blockSize,
        options.warmupIterations,
        options.measuredIterations,
        statistics,
        estimatedFlops,
        estimatedGflops,
        0.0,
        correctnessPassed,
        std::move(counterMeasurement)};
}

void writeLongDouble(std::ostream& output, long double value)
{
    output << std::setprecision(std::numeric_limits<long double>::max_digits10)
           << value;
}

void writeDouble(std::ostream& output, double value)
{
    output << std::setprecision(std::numeric_limits<double>::max_digits10)
           << value;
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
    if (event.scaledValue.has_value() &&
        std::isfinite(*event.scaledValue))
    {
        writeDouble(output, *event.scaledValue);
    }
    else
    {
        output << "null";
    }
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
    if (measurement.ipc.has_value() && std::isfinite(*measurement.ipc))
    {
        writeDouble(output, *measurement.ipc);
    }
    else
    {
        output << "null";
    }
    output << ", \"cache_miss_rate\": ";
    if (measurement.cacheMissRate.has_value() &&
        std::isfinite(*measurement.cacheMissRate))
    {
        writeDouble(output, *measurement.cacheMissRate);
    }
    else
    {
        output << "null";
    }
    output << ", \"error\": " << jsonEscape(measurement.error)
           << ", \"events\": [";
    for (std::size_t index = 0; index < measurement.events.size(); ++index)
    {
        output << (index == 0 ? "" : ",");
        writeCounterEventJson(output, measurement.events[index]);
    }
    output << "]}";
}
}

LatencyStatistics calculateLatencyStatistics(
    const std::vector<double>& elapsedMilliseconds)
{
    if (elapsedMilliseconds.empty())
    {
        throw std::invalid_argument(
            "Latency statistics require at least one measurement.");
    }
    for (const double elapsed : elapsedMilliseconds)
    {
        if (!std::isfinite(elapsed) || elapsed < 0.0)
        {
            throw std::invalid_argument(
                "Latency samples must be finite and non-negative.");
        }
    }

    std::vector<double> sorted = elapsedMilliseconds;
    std::sort(sorted.begin(), sorted.end());
    const std::size_t middle = sorted.size() / 2;
    const double median =
        sorted.size() % 2 == 0
            ? sorted[middle - 1] / 2.0 + sorted[middle] / 2.0
            : sorted[middle];

    long double mean = 0.0L;
    for (const double elapsed : elapsedMilliseconds)
    {
        mean += static_cast<long double>(elapsed) /
                static_cast<long double>(elapsedMilliseconds.size());
    }

    long double squaredDifferences = 0.0L;
    for (const double elapsed : elapsedMilliseconds)
    {
        const long double difference =
            static_cast<long double>(elapsed) - mean;
        squaredDifferences += difference * difference;
    }
    const long double variance =
        squaredDifferences /
        static_cast<long double>(elapsedMilliseconds.size());

    return LatencyStatistics{
        median,
        sorted.front(),
        static_cast<double>(mean),
        static_cast<double>(std::sqrt(variance)),
        sorted.back()};
}

double calculateSpeedup(
    double baselineMilliseconds,
    double candidateMilliseconds)
{
    if (!std::isfinite(baselineMilliseconds) ||
        !std::isfinite(candidateMilliseconds) ||
        baselineMilliseconds <= 0.0 || candidateMilliseconds <= 0.0)
    {
        throw std::invalid_argument(
            "Speedup requires finite, positive baseline and candidate times.");
    }
    return baselineMilliseconds / candidateMilliseconds;
}

BenchmarkReport runGemmBenchmarks(
    const std::vector<MatMulShape>& shapes,
    const BenchmarkOptions& options)
{
    validateOptions(options);
    if (shapes.empty())
    {
        throw std::invalid_argument(
            "At least one matrix dimension set is required.");
    }
    for (const MatMulShape& shape : shapes)
    {
        validateShape(shape);
    }

    BenchmarkReport report;
    if (options.collectHardwareCounters)
    {
        const HardwareCounterAvailability availability =
            detectHardwareCounters();
        report.hardwareCounters.requested = true;
        report.hardwareCounters.available = availability.available;
        report.hardwareCounters.provider = availability.provider;
        report.hardwareCounters.status = availability.status;
        report.hardwareCounters.reason = availability.error;
        report.hardwareCounters.events = availability.events;
    }
    for (std::size_t shapeIndex = 0; shapeIndex < shapes.size(); ++shapeIndex)
    {
        const MatMulShape& shape = shapes[shapeIndex];
        const Matrix a = makeInputMatrix(shape.m, shape.k, 1 + shapeIndex);
        const Matrix b = makeInputMatrix(shape.k, shape.n, 7 + shapeIndex);
        const LongMatrix reference = calculateReference(a, b);
        const std::size_t baselineIndex = report.records.size();
        report.records.push_back(measureConfiguration(
            shape,
            options,
            "Naive",
            std::nullopt,
            a,
            b,
            reference,
            options.collectHardwareCounters,
            [](const Matrix& left, const Matrix& right) {
                return gemm_naive(left, right);
            }));

        for (const std::size_t blockSize : options.blockSizes)
        {
            report.records.push_back(measureConfiguration(
                shape,
                options,
                "Blocked",
                blockSize,
                a,
                b,
                reference,
                options.collectHardwareCounters,
                [blockSize](const Matrix& left, const Matrix& right) {
                    return gemm_blocked(left, right, blockSize);
                }));
        }

        report.records.push_back(measureConfiguration(
            shape,
            options,
            "SIMD",
            std::nullopt,
            a,
            b,
            reference,
            options.collectHardwareCounters,
            [](const Matrix& left, const Matrix& right) {
                return gemm_simd(left, right);
            }));

        const double baselineMilliseconds =
            report.records[baselineIndex].latency.medianMilliseconds;
        for (std::size_t index = baselineIndex;
             index < report.records.size();
             ++index)
        {
            report.records[index].speedupVsNaive = calculateSpeedup(
                baselineMilliseconds,
                report.records[index].latency.medianMilliseconds);
        }
    }
    return report;
}

std::string serializeCsv(const BenchmarkReport& report)
{
    std::ostringstream output;
    output.imbue(std::locale::classic());
    output << "m,k,n,kernel,block_size,warmup_count,repetition_count,"
              "median_ms,min_ms,mean_ms,stddev_ms,estimated_flops,"
              "max_ms,"
              "estimated_gflops,speedup_vs_naive,correctness,"
              "hardware_counters_available,hardware_counters_reason,"
              "counter_provider,counter_event,event_available,"
              "raw_counter_value,scaled_counter_value,"
              "counter_measurement_status,ipc,cache_miss_rate,"
              "counter_error\n";
    for (const BenchmarkRecord& record : report.records)
    {
        const auto writeRowPrefix = [&]() {
            output << record.shape.m << ',' << record.shape.k << ','
                   << record.shape.n << ',' << csvEscape(record.kernelName) << ',';
            if (record.blockSize)
            {
                output << *record.blockSize;
            }
            output << ',' << record.warmupCount << ','
                   << record.repetitionCount << ',';
            writeDouble(output, record.latency.medianMilliseconds);
            output << ',';
            writeDouble(output, record.latency.minimumMilliseconds);
            output << ',';
            writeDouble(output, record.latency.meanMilliseconds);
            output << ',';
            writeDouble(output, record.latency.standardDeviationMilliseconds);
            output << ',';
            writeLongDouble(output, record.estimatedFlops);
            output << ',';
            writeDouble(output, record.latency.maximumMilliseconds);
            output << ',';
            writeLongDouble(output, record.estimatedGflops);
            output << ',';
            writeDouble(output, record.speedupVsNaive);
            output << ',' << (record.correctnessPassed ? "PASS" : "FAIL")
                   << ',' << (report.hardwareCounters.available ? "true" : "false")
                   << ',' << csvEscape(report.hardwareCounters.reason)
                   << ',' << csvEscape(record.hardwareCounterMeasurement.provider)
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
                writeDouble(output, *measurement.ipc);
            }
            output << ',';
            if (measurement.cacheMissRate.has_value())
            {
                writeDouble(output, *measurement.cacheMissRate);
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
                    writeDouble(output, *event.scaledValue);
                }
                output << ',' << csvEscape(event.status) << ',';
                if (measurement.ipc.has_value())
                {
                    writeDouble(output, *measurement.ipc);
                }
                output << ',';
                if (measurement.cacheMissRate.has_value())
                {
                    writeDouble(output, *measurement.cacheMissRate);
                }
                output << ',' << csvEscape(
                    event.error.empty() ? measurement.error : event.error)
                       << '\n';
            }
        }
    }
    return output.str();
}

std::string serializeJson(const BenchmarkReport& report)
{
    std::ostringstream output;
    output.imbue(std::locale::classic());
    output << "{\n  \"benchmark\": \"gemm_fp64\",\n  \"metadata\": "
           << serializeSystemMetadataJson(collectSystemMetadata())
           << ",\n  \"hardware_counters\": {\"available\": "
           << (report.hardwareCounters.available ? "true" : "false")
           << ", \"requested\": "
           << (report.hardwareCounters.requested ? "true" : "false")
           << ", \"provider\": "
           << jsonEscape(report.hardwareCounters.provider)
           << ", \"status\": "
           << jsonEscape(report.hardwareCounters.status)
           << ", \"reason\": "
           << jsonEscape(report.hardwareCounters.reason)
           << ", \"events\": [";
    for (std::size_t index = 0;
         index < report.hardwareCounters.events.size();
         ++index)
    {
        const CounterEventValue& event = report.hardwareCounters.events[index];
        output << (index == 0 ? "" : ",")
               << "{\"name\": " << jsonEscape(event.name)
               << ", \"available\": "
               << (event.available ? "true" : "false")
               << ", \"measurement_status\": " << jsonEscape(event.status)
               << ", \"error\": " << jsonEscape(event.error) << '}';
    }
    output << "]},\n  \"records\": [";
    for (std::size_t index = 0; index < report.records.size(); ++index)
    {
        const BenchmarkRecord& record = report.records[index];
        output << (index == 0 ? "\n    {" : ",\n    {");
        writeRecordPrefix(output, record);
        output << ", \"warmup_count\": " << record.warmupCount
               << ", \"repetition_count\": " << record.repetitionCount
               << ", \"latency_ms\": {\"median\": ";
        writeDouble(output, record.latency.medianMilliseconds);
        output << ", \"minimum\": ";
        writeDouble(output, record.latency.minimumMilliseconds);
        output << ", \"mean\": ";
        writeDouble(output, record.latency.meanMilliseconds);
        output << ", \"standard_deviation\": ";
        writeDouble(output, record.latency.standardDeviationMilliseconds);
        output << ", \"maximum\": ";
        writeDouble(output, record.latency.maximumMilliseconds);
        output << "}, \"estimated_flops\": ";
        writeLongDouble(output, record.estimatedFlops);
        output << ", \"estimated_gflops\": ";
        writeLongDouble(output, record.estimatedGflops);
        output << ", \"speedup_vs_naive\": ";
        writeDouble(output, record.speedupVsNaive);
        output << ", \"correctness\": "
               << jsonEscape(record.correctnessPassed ? "PASS" : "FAIL")
               << ", \"hardware_counters\": ";
        writeCounterMeasurementJson(
            output, record.hardwareCounterMeasurement);
        output << '}';
    }
    if (!report.records.empty())
    {
        output << '\n' << "  ";
    }
    output << "]\n}\n";
    return output.str();
}
}
}
