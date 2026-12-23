#include "profiling/performance_regression.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <variant>

#if defined(_WIN32)
#include <windows.h>
#elif defined(__linux__)
#include <sys/utsname.h>
#endif

#if defined(__GNUC__) && (defined(__i386__) || defined(__x86_64__))
#include <cpuid.h>
#elif defined(_MSC_VER) && (defined(_M_IX86) || defined(_M_X64))
#include <intrin.h>
#endif

namespace cachesense
{
namespace profiling
{
namespace
{
struct JsonValue
{
    using Object = std::map<std::string, JsonValue>;
    using Array = std::vector<JsonValue>;
    using Storage =
        std::variant<std::nullptr_t, bool, double, std::string, Object, Array>;
    Storage value;
};

class JsonParser
{
public:
    explicit JsonParser(const std::string& input) : input_(input) {}

    JsonValue parse()
    {
        skipWhitespace();
        JsonValue result = parseValue();
        skipWhitespace();
        if (position_ != input_.size())
        {
            fail("Trailing data after JSON value");
        }
        return result;
    }

private:
    const std::string& input_;
    std::size_t position_ = 0;

    [[noreturn]] void fail(const std::string& message) const
    {
        throw std::invalid_argument(
            "Malformed JSON at byte " + std::to_string(position_) + ": " +
            message);
    }

    void skipWhitespace()
    {
        while (position_ < input_.size() &&
               (input_[position_] == ' ' || input_[position_] == '\t' ||
                input_[position_] == '\r' || input_[position_] == '\n'))
        {
            ++position_;
        }
    }

    bool consume(char expected)
    {
        if (position_ < input_.size() && input_[position_] == expected)
        {
            ++position_;
            return true;
        }
        return false;
    }

    JsonValue parseValue()
    {
        skipWhitespace();
        if (position_ >= input_.size())
        {
            fail("Expected a JSON value");
        }
        switch (input_[position_])
        {
        case '{':
            return JsonValue{parseObject()};
        case '[':
            return JsonValue{parseArray()};
        case '"':
            return JsonValue{parseString()};
        case 't':
            parseLiteral("true");
            return JsonValue{true};
        case 'f':
            parseLiteral("false");
            return JsonValue{false};
        case 'n':
            parseLiteral("null");
            return JsonValue{nullptr};
        default:
            if (input_[position_] == '-' ||
                (input_[position_] >= '0' && input_[position_] <= '9'))
            {
                return JsonValue{parseNumber()};
            }
            fail("Unexpected token");
        }
    }

    JsonValue::Object parseObject()
    {
        JsonValue::Object object;
        ++position_;
        skipWhitespace();
        if (consume('}'))
        {
            return object;
        }
        while (true)
        {
            skipWhitespace();
            if (position_ >= input_.size() || input_[position_] != '"')
            {
                fail("Expected object key");
            }
            std::string key = parseString();
            skipWhitespace();
            if (!consume(':'))
            {
                fail("Expected ':' after object key");
            }
            JsonValue value = parseValue();
            if (!object.emplace(std::move(key), std::move(value)).second)
            {
                fail("Duplicate object key");
            }
            skipWhitespace();
            if (consume('}'))
            {
                break;
            }
            if (!consume(','))
            {
                fail("Expected ',' or '}' in object");
            }
        }
        return object;
    }

    JsonValue::Array parseArray()
    {
        JsonValue::Array array;
        ++position_;
        skipWhitespace();
        if (consume(']'))
        {
            return array;
        }
        while (true)
        {
            array.push_back(parseValue());
            skipWhitespace();
            if (consume(']'))
            {
                break;
            }
            if (!consume(','))
            {
                fail("Expected ',' or ']' in array");
            }
        }
        return array;
    }

    std::string parseString()
    {
        if (!consume('"'))
        {
            fail("Expected string");
        }
        std::string result;
        while (position_ < input_.size())
        {
            const unsigned char character =
                static_cast<unsigned char>(input_[position_++]);
            if (character == '"')
            {
                return result;
            }
            if (character < 0x20)
            {
                fail("Unescaped control character in string");
            }
            if (character != '\\')
            {
                result.push_back(static_cast<char>(character));
                continue;
            }
            if (position_ >= input_.size())
            {
                fail("Incomplete escape sequence");
            }
            const char escape = input_[position_++];
            switch (escape)
            {
            case '"':
            case '\\':
            case '/':
                result.push_back(escape);
                break;
            case 'b':
                result.push_back('\b');
                break;
            case 'f':
                result.push_back('\f');
                break;
            case 'n':
                result.push_back('\n');
                break;
            case 'r':
                result.push_back('\r');
                break;
            case 't':
                result.push_back('\t');
                break;
            case 'u':
                parseUnicodeEscape(result);
                break;
            default:
                fail("Invalid string escape");
            }
        }
        fail("Unterminated string");
    }

    void parseUnicodeEscape(std::string& result)
    {
        if (input_.size() - position_ < 4)
        {
            fail("Incomplete unicode escape");
        }
        unsigned int codePoint = 0;
        for (int digit = 0; digit < 4; ++digit)
        {
            const char character = input_[position_++];
            codePoint <<= 4;
            if (character >= '0' && character <= '9')
            {
                codePoint |= static_cast<unsigned int>(character - '0');
            }
            else if (character >= 'a' && character <= 'f')
            {
                codePoint |= static_cast<unsigned int>(character - 'a' + 10);
            }
            else if (character >= 'A' && character <= 'F')
            {
                codePoint |= static_cast<unsigned int>(character - 'A' + 10);
            }
            else
            {
                fail("Invalid unicode escape");
            }
        }
        if (codePoint <= 0x7f)
        {
            result.push_back(static_cast<char>(codePoint));
        }
        else if (codePoint <= 0x7ff)
        {
            result.push_back(static_cast<char>(0xc0 | (codePoint >> 6)));
            result.push_back(static_cast<char>(0x80 | (codePoint & 0x3f)));
        }
        else
        {
            result.push_back(static_cast<char>(0xe0 | (codePoint >> 12)));
            result.push_back(
                static_cast<char>(0x80 | ((codePoint >> 6) & 0x3f)));
            result.push_back(static_cast<char>(0x80 | (codePoint & 0x3f)));
        }
    }

    double parseNumber()
    {
        const std::size_t begin = position_;
        consume('-');
        if (consume('0'))
        {
            if (position_ < input_.size() && input_[position_] >= '0' &&
                input_[position_] <= '9')
            {
                fail("Leading zero in number");
            }
        }
        else
        {
            if (position_ >= input_.size() || input_[position_] < '1' ||
                input_[position_] > '9')
            {
                fail("Invalid number");
            }
            while (position_ < input_.size() && input_[position_] >= '0' &&
                   input_[position_] <= '9')
            {
                ++position_;
            }
        }
        if (consume('.'))
        {
            const std::size_t fractionStart = position_;
            while (position_ < input_.size() && input_[position_] >= '0' &&
                   input_[position_] <= '9')
            {
                ++position_;
            }
            if (position_ == fractionStart)
            {
                fail("Missing fraction digits");
            }
        }
        if (position_ < input_.size() &&
            (input_[position_] == 'e' || input_[position_] == 'E'))
        {
            ++position_;
            if (position_ < input_.size() &&
                (input_[position_] == '+' || input_[position_] == '-'))
            {
                ++position_;
            }
            const std::size_t exponentStart = position_;
            while (position_ < input_.size() && input_[position_] >= '0' &&
                   input_[position_] <= '9')
            {
                ++position_;
            }
            if (position_ == exponentStart)
            {
                fail("Missing exponent digits");
            }
        }
        const std::string text = input_.substr(begin, position_ - begin);
        char* end = nullptr;
        const double value = std::strtod(text.c_str(), &end);
        if (end != text.c_str() + text.size() || !std::isfinite(value))
        {
            fail("Number is not finite or representable");
        }
        return value;
    }

    void parseLiteral(const char* literal)
    {
        for (const char* character = literal; *character != '\0'; ++character)
        {
            if (position_ >= input_.size() ||
                input_[position_++] != *character)
            {
                fail("Invalid literal");
            }
        }
    }
};

const JsonValue::Object& objectValue(
    const JsonValue& value,
    const char* context)
{
    const auto* object = std::get_if<JsonValue::Object>(&value.value);
    if (object == nullptr)
    {
        throw std::invalid_argument(
            std::string(context) + " must be a JSON object.");
    }
    return *object;
}

const JsonValue::Array& arrayValue(
    const JsonValue& value,
    const char* context)
{
    const auto* array = std::get_if<JsonValue::Array>(&value.value);
    if (array == nullptr)
    {
        throw std::invalid_argument(
            std::string(context) + " must be a JSON array.");
    }
    return *array;
}

const JsonValue& required(
    const JsonValue::Object& object,
    const char* name,
    const char* context)
{
    const auto found = object.find(name);
    if (found == object.end())
    {
        throw std::invalid_argument(
            std::string(context) + " is missing required field '" + name +
            "'.");
    }
    return found->second;
}

std::string stringValue(const JsonValue& value, const std::string& context)
{
    const auto* string = std::get_if<std::string>(&value.value);
    if (string == nullptr || string->empty())
    {
        throw std::invalid_argument(context + " must be a non-empty string.");
    }
    return *string;
}

double numberValue(const JsonValue& value, const std::string& context)
{
    const auto* number = std::get_if<double>(&value.value);
    if (number == nullptr || !std::isfinite(*number))
    {
        throw std::invalid_argument(context + " must be a finite number.");
    }
    return *number;
}

std::size_t sizeValue(const JsonValue& value, const std::string& context)
{
    const double number = numberValue(value, context);
    if (number < 0.0 || std::floor(number) != number ||
        number >= static_cast<double>(
                     std::numeric_limits<std::size_t>::max()))
    {
        throw std::invalid_argument(
            context + " must be a non-negative integer.");
    }
    return static_cast<std::size_t>(number);
}

bool boolValue(const JsonValue& value, const std::string& context)
{
    const auto* boolean = std::get_if<bool>(&value.value);
    if (boolean == nullptr)
    {
        throw std::invalid_argument(context + " must be a boolean.");
    }
    return *boolean;
}

std::string optionalString(
    const JsonValue::Object& object,
    const std::string& key,
    const std::string& fallback)
{
    const auto found = object.find(key);
    if (found == object.end())
    {
        return fallback;
    }
    return stringValue(found->second, key);
}

std::string escapeJson(const std::string& value)
{
    std::ostringstream output;
    output.imbue(std::locale::classic());
    output << '"';
    for (const unsigned char character : value)
    {
        switch (character)
        {
        case '"':
            output << "\\\"";
            break;
        case '\\':
            output << "\\\\";
            break;
        case '\b':
            output << "\\b";
            break;
        case '\f':
            output << "\\f";
            break;
        case '\n':
            output << "\\n";
            break;
        case '\r':
            output << "\\r";
            break;
        case '\t':
            output << "\\t";
            break;
        default:
            if (character < 0x20)
            {
                output << "\\u" << std::hex << std::setw(4)
                       << std::setfill('0')
                       << static_cast<unsigned int>(character)
                       << std::dec << std::setfill(' ');
            }
            else
            {
                output << static_cast<char>(character);
            }
        }
    }
    output << '"';
    return output.str();
}

std::string escapeCsv(const std::string& value)
{
    std::string output = "\"";
    for (const char character : value)
    {
        if (character == '"')
        {
            output += "\"\"";
        }
        else
        {
            output += character;
        }
    }
    output += '"';
    return output;
}

std::string numberText(double value)
{
    std::ostringstream output;
    output.imbue(std::locale::classic());
    output << std::setprecision(std::numeric_limits<double>::max_digits10)
           << value;
    return output.str();
}

void writeOptionalNumber(
    std::ostream& output,
    const std::optional<double>& number)
{
    if (number.has_value() && std::isfinite(*number))
    {
        output << numberText(*number);
    }
    else
    {
        output << "null";
    }
}

const JsonValue& parseFile(const std::string& path, JsonValue& storage)
{
    std::ifstream input(path, std::ios::binary);
    if (!input)
    {
        throw std::runtime_error("Unable to open JSON file: " + path);
    }
    std::ostringstream contents;
    contents << input.rdbuf();
    if (!input.good() && !input.eof())
    {
        throw std::runtime_error("Unable to read JSON file: " + path);
    }
    storage = JsonParser(contents.str()).parse();
    return storage;
}

void validateConfiguration(const BenchmarkConfiguration& configuration)
{
    if (configuration.workload.empty() ||
        configuration.implementation.empty() ||
        configuration.identity.empty())
    {
        throw std::invalid_argument(
            "Benchmark configuration identity fields cannot be empty.");
    }
    const double latencies[] = {
        configuration.medianMilliseconds,
        configuration.meanMilliseconds,
        configuration.standardDeviationMilliseconds,
        configuration.minimumMilliseconds};
    for (const double latency : latencies)
    {
        if (!std::isfinite(latency) || latency < 0.0)
        {
            throw std::invalid_argument(
                "Benchmark configuration contains an invalid latency.");
        }
    }
    if (configuration.medianMilliseconds <= 0.0 ||
        configuration.sampleCount == 0)
    {
        throw std::invalid_argument(
            "Benchmark median must be positive and sample count non-zero.");
    }
    if (configuration.minimumMilliseconds >
        configuration.medianMilliseconds)
    {
        throw std::invalid_argument(
            "Benchmark latency statistics are internally inconsistent.");
    }
    if (configuration.maximumMilliseconds.has_value() &&
        (!std::isfinite(*configuration.maximumMilliseconds) ||
         *configuration.maximumMilliseconds < configuration.medianMilliseconds))
    {
        throw std::invalid_argument(
            "Benchmark maximum latency is internally inconsistent.");
    }
}

void validateSnapshot(const BenchmarkSnapshot& snapshot)
{
    if (snapshot.benchmark.empty() || snapshot.configurations.empty())
    {
        throw std::invalid_argument(
            "Benchmark snapshot must identify a benchmark and contain records.");
    }
    const auto unavailable = [](const std::string& value) {
        return value.empty() || value == "unknown" ||
               value == "unspecified";
    };
    if (unavailable(snapshot.metadata.os) ||
        unavailable(snapshot.metadata.architecture) ||
        unavailable(snapshot.metadata.cpu) ||
        unavailable(snapshot.metadata.compiler) ||
        unavailable(snapshot.metadata.buildType))
    {
        throw std::invalid_argument(
            "Benchmark snapshot is missing required system metadata.");
    }
    std::set<std::string> identities;
    for (const BenchmarkConfiguration& configuration :
         snapshot.configurations)
    {
        validateConfiguration(configuration);
        if (!identities.insert(configuration.identity).second)
        {
            throw std::invalid_argument(
                "Benchmark snapshot contains duplicate configuration identities.");
        }
    }
}

SystemMetadata parseSystemMetadata(const JsonValue& value)
{
    const auto& object = objectValue(value, "metadata");
    SystemMetadata metadata;
    metadata.os = stringValue(required(object, "os", "metadata"), "metadata.os");
    metadata.architecture = stringValue(
        required(object, "architecture", "metadata"), "metadata.architecture");
    metadata.cpu =
        stringValue(required(object, "cpu", "metadata"), "metadata.cpu");
    metadata.compiler = stringValue(
        required(object, "compiler", "metadata"), "metadata.compiler");
    metadata.buildType = stringValue(
        required(object, "build_type", "metadata"), "metadata.build_type");
    return metadata;
}

std::string serializeMetadataFields(const SystemMetadata& metadata)
{
    return "\"os\": " + escapeJson(metadata.os) +
           ", \"architecture\": " + escapeJson(metadata.architecture) +
           ", \"cpu\": " + escapeJson(metadata.cpu) +
           ", \"compiler\": " + escapeJson(metadata.compiler) +
           ", \"build_type\": " + escapeJson(metadata.buildType);
}

std::string makeIdentity(
    const std::string& benchmark,
    const std::string& workload,
    const std::string& implementation,
    const std::string& configuration)
{
    return benchmark + "|" + workload + "|" + implementation + "|" +
           configuration;
}

std::string parseCounterStatus(const JsonValue& record)
{
    const auto& object = objectValue(record, "benchmark record");
    const auto found = object.find("hardware_counters");
    if (found != object.end())
    {
        const auto& counters = objectValue(found->second, "hardware_counters");
        return optionalString(counters, "status", "not_reported");
    }
    const auto topLevel = object.find("hardware_counters_available");
    if (topLevel != object.end())
    {
        return boolValue(topLevel->second, "hardware_counters_available")
                   ? "available"
                   : "unavailable";
    }
    return "not_reported";
}

std::string serializeConfigurationJson(
    const BenchmarkConfiguration& configuration)
{
    std::ostringstream output;
    output.imbue(std::locale::classic());
    output << "{\"workload\": " << escapeJson(configuration.workload)
           << ", \"implementation\": "
           << escapeJson(configuration.implementation)
           << ", \"identity\": " << escapeJson(configuration.identity)
           << ", \"median_ms\": "
           << numberText(configuration.medianMilliseconds)
           << ", \"mean_ms\": " << numberText(configuration.meanMilliseconds)
           << ", \"standard_deviation_ms\": "
           << numberText(configuration.standardDeviationMilliseconds)
           << ", \"minimum_ms\": "
           << numberText(configuration.minimumMilliseconds)
           << ", \"maximum_ms\": ";
    writeOptionalNumber(output, configuration.maximumMilliseconds);
    output
           << ", \"sample_count\": " << configuration.sampleCount
           << ", \"correctness\": "
           << escapeJson(configuration.correctnessPassed ? "PASS" : "FAIL")
           << ", \"counter_provider\": "
           << escapeJson(configuration.counterProvider)
           << ", \"counter_status\": "
           << escapeJson(configuration.counterStatus) << '}';
    return output.str();
}

std::string currentUtcTimestamp()
{
    const std::time_t now = std::time(nullptr);
    std::tm utc{};
#if defined(_WIN32)
    gmtime_s(&utc, &now);
#else
    gmtime_r(&now, &utc);
#endif
    std::ostringstream output;
    output << std::put_time(&utc, "%Y-%m-%dT%H:%M:%SZ");
    return output.str();
}

std::string readCpuName()
{
#if defined(_WIN32)
    char buffer[512]{};
    const DWORD length = GetEnvironmentVariableA(
        "PROCESSOR_IDENTIFIER", buffer, static_cast<DWORD>(sizeof(buffer)));
    if (length > 0 && length < sizeof(buffer))
    {
        return std::string(buffer, length);
    }
#elif defined(__linux__)
    std::ifstream cpuInfo("/proc/cpuinfo");
    std::string line;
    while (std::getline(cpuInfo, line))
    {
        const std::string key = "model name";
        const std::size_t colon = line.find(':');
        if (colon != std::string::npos &&
            line.substr(0, colon).find(key) != std::string::npos)
        {
            const std::size_t first = line.find_first_not_of(" \t", colon + 1);
            return first == std::string::npos ? "unknown"
                                               : line.substr(first);
        }
    }
#endif
    return "unknown";
}

std::string readOsName()
{
#if defined(_WIN32)
    return "Windows";
#elif defined(__linux__)
    struct utsname information{};
    if (uname(&information) == 0)
    {
        return std::string(information.sysname) + " " + information.release;
    }
    return "Linux";
#elif defined(__APPLE__)
    return "macOS";
#else
    return "unknown";
#endif
}

std::string readArchitecture()
{
#if defined(_M_X64) || defined(__x86_64__)
    return "x86_64";
#elif defined(_M_IX86) || defined(__i386__)
    return "x86";
#elif defined(_M_ARM64) || defined(__aarch64__)
    return "arm64";
#elif defined(_M_ARM) || defined(__arm__)
    return "arm";
#else
    return "unknown";
#endif
}

std::string readCompiler()
{
#if defined(__clang__)
    return std::string("Clang ") + __clang_version__;
#elif defined(__GNUC__)
    return std::string("GCC ") + __VERSION__;
#elif defined(_MSC_VER)
    return "MSVC " + std::to_string(_MSC_VER);
#else
    return "unknown";
#endif
}

std::string readCpuMetadata()
{
    const std::string name = readCpuName();
#if defined(__GNUC__) && (defined(__i386__) || defined(__x86_64__))
    unsigned int maximumExtendedLeaf = 0;
    unsigned int ebx = 0;
    unsigned int ecx = 0;
    unsigned int edx = 0;
    if (__get_cpuid(
            0x80000000, &maximumExtendedLeaf, &ebx, &ecx, &edx) &&
        maximumExtendedLeaf >= 0x80000004)
    {
        std::array<unsigned int, 12> words{};
        char brand[49]{};
        for (unsigned int index = 0; index < 3; ++index)
        {
            __get_cpuid(
                0x80000002 + index,
                &words[index * 4],
                &words[index * 4 + 1],
                &words[index * 4 + 2],
                &words[index * 4 + 3]);
        }
        std::memcpy(brand, words.data(), 48);
        const std::string brandName(brand);
        if (!brandName.empty())
        {
            return brandName;
        }
    }
#elif defined(_MSC_VER) && (defined(_M_IX86) || defined(_M_X64))
    int registers[4]{};
    __cpuid(registers, static_cast<int>(0x80000000));
    if (static_cast<unsigned int>(registers[0]) >= 0x80000004)
    {
        std::array<int, 12> words{};
        char brand[49]{};
        for (int index = 0; index < 3; ++index)
        {
            __cpuid(&registers[0], 0x80000002 + index);
            for (int registerIndex = 0; registerIndex < 4; ++registerIndex)
            {
                words[static_cast<std::size_t>(index * 4 + registerIndex)] =
                    registers[registerIndex];
            }
        }
        std::memcpy(brand, words.data(), 48);
        if (brand[0] != '\0')
        {
            return std::string(brand);
        }
    }
#endif
    return name;
}

std::string readBuildType()
{
#ifdef CACHESENSE_BUILD_TYPE
    return CACHESENSE_BUILD_TYPE;
#else
    return "unspecified";
#endif
}

std::string metadataMismatch(
    const SystemMetadata& baseline,
    const SystemMetadata& current)
{
    std::vector<std::string> differences;
    const auto unknown = [](const std::string& value) {
        return value.empty() || value == "unknown" ||
               value == "unspecified";
    };
    if (unknown(baseline.os) || unknown(current.os))
    {
        differences.push_back("OS metadata unavailable");
    }
    if (unknown(baseline.architecture) || unknown(current.architecture))
    {
        differences.push_back("architecture metadata unavailable");
    }
    if (unknown(baseline.cpu) || unknown(current.cpu))
    {
        differences.push_back("CPU metadata unavailable");
    }
    if (unknown(baseline.compiler) || unknown(current.compiler))
    {
        differences.push_back("compiler metadata unavailable");
    }
    if (unknown(baseline.buildType) || unknown(current.buildType))
    {
        differences.push_back("build type metadata unavailable");
    }
    if (baseline.os != current.os)
    {
        differences.push_back("OS");
    }
    if (baseline.architecture != current.architecture)
    {
        differences.push_back("architecture");
    }
    if (baseline.cpu != current.cpu)
    {
        differences.push_back("CPU");
    }
    if (baseline.compiler != current.compiler)
    {
        differences.push_back("compiler");
    }
    if (baseline.buildType != current.buildType)
    {
        differences.push_back("build type");
    }
    if (differences.empty())
    {
        return {};
    }
    std::ostringstream result;
    result << "Environment mismatch:";
    for (std::size_t index = 0; index < differences.size(); ++index)
    {
        result << (index == 0 ? " " : ", ") << differences[index];
    }
    return result.str();
}

std::string configurationGroup(
    const std::string& workload,
    const std::string& implementation)
{
    return workload + "|" + implementation;
}

void validateThresholds(const RegressionThresholds& thresholds)
{
    if (!std::isfinite(thresholds.warningPercent) ||
        !std::isfinite(thresholds.failurePercent) ||
        thresholds.warningPercent < 0.0 ||
        thresholds.failurePercent <= thresholds.warningPercent)
    {
        throw std::invalid_argument(
            "Failure threshold must be finite and greater than the "
            "non-negative warning threshold.");
    }
    if (thresholds.minimumSamples < 2)
    {
        throw std::invalid_argument(
            "Minimum sample count must be at least two.");
    }
    if (!std::isfinite(thresholds.maximumCoefficientOfVariation) ||
        thresholds.maximumCoefficientOfVariation < 0.0)
    {
        throw std::invalid_argument(
            "Maximum coefficient of variation must be finite and non-negative.");
    }
}

std::optional<double> coefficientOfVariation(
    const BenchmarkConfiguration& configuration)
{
    if (configuration.meanMilliseconds <= 0.0 ||
        !std::isfinite(configuration.standardDeviationMilliseconds))
    {
        return std::nullopt;
    }
    return configuration.standardDeviationMilliseconds /
           configuration.meanMilliseconds;
}

std::string serializeComparisonJson(const RegressionComparison& comparison)
{
    std::ostringstream output;
    output.imbue(std::locale::classic());
    output << "{\"workload\": " << escapeJson(comparison.workload)
           << ", \"implementation\": "
           << escapeJson(comparison.implementation)
           << ", \"baseline_median_ms\": ";
    writeOptionalNumber(output, comparison.baselineMedianMilliseconds);
    output << ", \"current_median_ms\": ";
    writeOptionalNumber(output, comparison.currentMedianMilliseconds);
    output << ", \"absolute_difference_ms\": ";
    writeOptionalNumber(output, comparison.absoluteDifferenceMilliseconds);
    output << ", \"percentage_change\": ";
    writeOptionalNumber(output, comparison.percentageChange);
    output << ", \"threshold_percent\": ";
    writeOptionalNumber(output, comparison.thresholdPercent);
    output << ", \"baseline_sample_count\": "
           << comparison.baselineSampleCount
           << ", \"current_sample_count\": "
           << comparison.currentSampleCount
           << ", \"status\": " << escapeJson(comparison.status)
           << ", \"explanation\": " << escapeJson(comparison.explanation)
           << ", \"counter_provider\": "
           << escapeJson(comparison.counterProvider)
           << ", \"counter_status\": "
           << escapeJson(comparison.counterStatus) << '}';
    return output.str();
}

void parseConfigurationRecord(
    const JsonValue& recordValue,
    const std::string& benchmark,
    const JsonValue::Object& reportObject,
    BenchmarkSnapshot& snapshot)
{
    const auto& record = objectValue(recordValue, "benchmark record");
    BenchmarkConfiguration configuration;
    std::string workload;
    std::string implementation;
    std::ostringstream identity;
    identity.imbue(std::locale::classic());

    if (benchmark == "gemm_fp64")
    {
        const std::size_t m =
            sizeValue(required(record, "m", "GEMM record"), "GEMM m");
        const std::size_t k =
            sizeValue(required(record, "k", "GEMM record"), "GEMM k");
        const std::size_t n =
            sizeValue(required(record, "n", "GEMM record"), "GEMM n");
        implementation = stringValue(
            required(record, "kernel", "GEMM record"), "GEMM kernel");
        workload = "matmul:" + std::to_string(m) + "x" +
                   std::to_string(k) + "x" + std::to_string(n);
        identity << "m=" << m << ";k=" << k << ";n=" << n
                 << ";kernel=" << implementation;
        const JsonValue& block = required(record, "block_size", "GEMM record");
        if (std::get_if<std::nullptr_t>(&block.value) == nullptr)
        {
            const std::size_t blockSize = sizeValue(block, "GEMM block_size");
            identity << ";block_size=" << blockSize;
        }
        else
        {
            identity << ";block_size=null";
        }
    }
    else if (benchmark == "conv2d_fp32")
    {
        workload = stringValue(
            required(record, "workload_id", "Conv2D record"),
            "Conv2D workload_id");
        implementation = stringValue(
            required(record, "implementation", "Conv2D record"),
            "Conv2D implementation");
        const auto& options = objectValue(
            required(reportObject, "options", "Conv2D report"),
            "Conv2D options");
        const std::size_t tileSize = sizeValue(
            required(options, "tile_size", "Conv2D options"),
            "Conv2D tile_size");
        const auto& input = objectValue(
            required(record, "input", "Conv2D record"), "Conv2D input");
        const auto& kernel = objectValue(
            required(record, "kernel", "Conv2D record"), "Conv2D kernel");
        const auto& stride = objectValue(
            required(record, "stride", "Conv2D record"), "Conv2D stride");
        const auto& padding = objectValue(
            required(record, "padding", "Conv2D record"), "Conv2D padding");
        const auto& output = objectValue(
            required(record, "output", "Conv2D record"), "Conv2D output");
        identity << "n=" << sizeValue(required(input, "n", "input"), "input.n")
                 << ";cin="
                 << sizeValue(required(input, "cin", "input"), "input.cin")
                 << ";hin="
                 << sizeValue(required(input, "hin", "input"), "input.hin")
                 << ";win="
                 << sizeValue(required(input, "win", "input"), "input.win")
                 << ";cout="
                 << sizeValue(
                        required(record, "output_channels", "Conv2D record"),
                        "output_channels")
                 << ";kh="
                 << sizeValue(
                        required(kernel, "height", "kernel"), "kernel.height")
                 << ";kw="
                 << sizeValue(
                        required(kernel, "width", "kernel"), "kernel.width")
                 << ";sh="
                 << sizeValue(
                        required(stride, "height", "stride"), "stride.height")
                 << ";sw="
                 << sizeValue(
                        required(stride, "width", "stride"), "stride.width")
                 << ";ph="
                 << sizeValue(
                        required(padding, "height", "padding"),
                        "padding.height")
                 << ";pw="
                 << sizeValue(
                        required(padding, "width", "padding"),
                        "padding.width")
                 << ";oh="
                 << sizeValue(
                        required(output, "height", "output"), "output.height")
                 << ";ow="
                 << sizeValue(
                        required(output, "width", "output"), "output.width")
                 << ";implementation=" << implementation
                 << ";tile_size=" << tileSize;
    }
    else
    {
        throw std::invalid_argument("Unsupported benchmark report schema.");
    }

    configuration.workload = workload;
    configuration.implementation = implementation;
    configuration.identity =
        makeIdentity(benchmark, workload, implementation, identity.str());
    const auto& latency = objectValue(
        required(record, "latency_ms", "benchmark record"),
        "latency_ms");
    configuration.medianMilliseconds = numberValue(
        required(latency, "median", "latency_ms"), "latency median");
    configuration.meanMilliseconds = numberValue(
        required(latency, "mean", "latency_ms"), "latency mean");
    configuration.standardDeviationMilliseconds = numberValue(
        required(
            latency,
            benchmark == "gemm_fp64" ? "standard_deviation"
                                     : "standard_deviation",
            "latency_ms"),
        "latency standard deviation");
    configuration.minimumMilliseconds = numberValue(
        required(latency, "minimum", "latency_ms"), "latency minimum");
    const auto maximum = latency.find("maximum");
    if (maximum != latency.end() &&
        std::get_if<std::nullptr_t>(&maximum->second.value) == nullptr)
    {
        configuration.maximumMilliseconds =
            numberValue(maximum->second, "latency maximum");
    }
    configuration.sampleCount = sizeValue(
        required(
            record,
            benchmark == "gemm_fp64" ? "repetition_count" : "iteration_count",
            "benchmark record"),
        "benchmark sample count");
    const std::string correctness = stringValue(
        required(record, "correctness", "benchmark record"),
        "benchmark correctness");
    if (correctness != "PASS" && correctness != "FAIL")
    {
        throw std::invalid_argument(
            "Benchmark correctness must be PASS or FAIL.");
    }
    configuration.correctnessPassed = correctness == "PASS";

    const auto counterObject = record.find("hardware_counters");
    if (counterObject != record.end())
    {
        const auto& counters =
            objectValue(counterObject->second, "hardware_counters");
        configuration.counterProvider =
            optionalString(counters, "provider", "not_reported");
        configuration.counterStatus =
            optionalString(counters, "status", "not_reported");
    }
    else
    {
        configuration.counterProvider =
            optionalString(reportObject, "provider", "not_reported");
        configuration.counterStatus = parseCounterStatus(recordValue);
    }
    validateConfiguration(configuration);
    snapshot.configurations.push_back(std::move(configuration));
}

void validateStore(const BaselineStore& store)
{
    std::set<std::string> names;
    for (const PerformanceBaseline& baseline : store.baselines)
    {
        if (baseline.name.empty() || baseline.createdAtUtc.empty())
        {
            throw std::invalid_argument(
                "Baseline name and creation timestamp are required.");
        }
        if (!names.insert(baseline.name).second)
        {
            throw std::invalid_argument(
                "Baseline store contains duplicate names.");
        }
        validateSnapshot(baseline.snapshot);
    }
}
}

SystemMetadata collectSystemMetadata()
{
    return SystemMetadata{
        readOsName(),
        readArchitecture(),
        readCpuMetadata(),
        readCompiler(),
        readBuildType()};
}

std::string serializeSystemMetadataJson(const SystemMetadata& metadata)
{
    return "{" + serializeMetadataFields(metadata) + "}";
}

BenchmarkSnapshot loadBenchmarkSnapshot(const std::string& path)
{
    JsonValue parsed;
    const auto& root = objectValue(parseFile(path, parsed), "benchmark report");
    BenchmarkSnapshot snapshot;
    if (root.find("benchmark") != root.end())
    {
        snapshot.benchmark = stringValue(root.at("benchmark"), "benchmark");
    }
    else if (root.find("hardware_counters") != root.end())
    {
        snapshot.benchmark = "gemm_fp64";
    }
    else if (root.find("options") != root.end())
    {
        snapshot.benchmark = "conv2d_fp32";
    }
    else
    {
        throw std::invalid_argument(
            "Unrecognized benchmark report: expected GEMM or Conv2D schema.");
    }

    const auto metadata = root.find("metadata");
    if (metadata == root.end())
    {
        throw std::invalid_argument(
            "Benchmark report is missing system metadata; regenerate the "
            "report with the current profiler before saving or comparing.");
    }
    snapshot.metadata = parseSystemMetadata(metadata->second);
    const JsonValue::Array* records = nullptr;
    if (snapshot.benchmark == "gemm_fp64")
    {
        records = &arrayValue(
            required(root, "records", "GEMM report"), "GEMM records");
    }
    else if (snapshot.benchmark == "conv2d_fp32")
    {
        records = &arrayValue(
            required(root, "records", "Conv2D report"), "Conv2D records");
    }
    else
    {
        throw std::invalid_argument(
            "Unsupported benchmark type: " + snapshot.benchmark);
    }
    for (const JsonValue& record : *records)
    {
        parseConfigurationRecord(record, snapshot.benchmark, root, snapshot);
    }
    validateSnapshot(snapshot);
    return snapshot;
}

BaselineStore loadBaselineStore(const std::string& path)
{
    JsonValue parsed;
    const auto& root = objectValue(parseFile(path, parsed), "baseline store");
    const std::size_t schemaVersion = sizeValue(
        required(root, "schema_version", "baseline store"),
        "baseline schema_version");
    if (schemaVersion != 1)
    {
        throw std::invalid_argument(
            "Unsupported baseline schema_version: " +
            std::to_string(schemaVersion));
    }
    BaselineStore store;
    const JsonValue::Array& baselines = arrayValue(
        required(root, "baselines", "baseline store"), "baselines");
    for (const JsonValue& baselineValue : baselines)
    {
        const auto& object = objectValue(baselineValue, "baseline");
        PerformanceBaseline baseline;
        baseline.name =
            stringValue(required(object, "name", "baseline"), "baseline.name");
        baseline.createdAtUtc = stringValue(
            required(object, "created_at_utc", "baseline"),
            "baseline.created_at_utc");
        const auto& snapshot = objectValue(
            required(object, "snapshot", "baseline"), "baseline.snapshot");
        baseline.snapshot.benchmark = stringValue(
            required(snapshot, "benchmark", "snapshot"), "snapshot.benchmark");
        baseline.snapshot.metadata = parseSystemMetadata(
            required(snapshot, "metadata", "snapshot"));
        const JsonValue::Array& configurations = arrayValue(
            required(snapshot, "configurations", "snapshot"),
            "snapshot.configurations");
        for (const JsonValue& configValue : configurations)
        {
            const auto& config = objectValue(configValue, "configuration");
            BenchmarkConfiguration item;
            item.workload = stringValue(
                required(config, "workload", "configuration"),
                "configuration.workload");
            item.implementation = stringValue(
                required(config, "implementation", "configuration"),
                "configuration.implementation");
            item.identity = stringValue(
                required(config, "identity", "configuration"),
                "configuration.identity");
            item.medianMilliseconds = numberValue(
                required(config, "median_ms", "configuration"),
                "configuration.median_ms");
            item.meanMilliseconds = numberValue(
                required(config, "mean_ms", "configuration"),
                "configuration.mean_ms");
            item.standardDeviationMilliseconds = numberValue(
                required(config, "standard_deviation_ms", "configuration"),
                "configuration.standard_deviation_ms");
            item.minimumMilliseconds = numberValue(
                required(config, "minimum_ms", "configuration"),
                "configuration.minimum_ms");
            const auto maximum = config.find("maximum_ms");
            if (maximum != config.end() &&
                std::get_if<std::nullptr_t>(&maximum->second.value) == nullptr)
            {
                item.maximumMilliseconds = numberValue(
                    maximum->second, "configuration.maximum_ms");
            }
            item.sampleCount = sizeValue(
                required(config, "sample_count", "configuration"),
                "configuration.sample_count");
            const std::string correctness = stringValue(
                required(config, "correctness", "configuration"),
                "configuration.correctness");
            if (correctness != "PASS" && correctness != "FAIL")
            {
                throw std::invalid_argument(
                    "Baseline correctness must be PASS or FAIL.");
            }
            item.correctnessPassed = correctness == "PASS";
            item.counterProvider = optionalString(
                config, "counter_provider", "not_reported");
            item.counterStatus =
                optionalString(config, "counter_status", "not_reported");
            baseline.snapshot.configurations.push_back(std::move(item));
        }
        store.baselines.push_back(std::move(baseline));
    }
    validateStore(store);
    return store;
}

void saveBaselineStore(const std::string& path, const BaselineStore& store)
{
    validateStore(store);
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output)
    {
        throw std::runtime_error("Unable to open baseline file: " + path);
    }
    output << serializeBaselineStoreJson(store);
    output.flush();
    if (!output)
    {
        throw std::runtime_error("Unable to write baseline file: " + path);
    }
}

void addPerformanceBaseline(
    BaselineStore& store,
    const std::string& name,
    BenchmarkSnapshot snapshot)
{
    if (name.empty())
    {
        throw std::invalid_argument("Baseline name cannot be empty.");
    }
    validateSnapshot(snapshot);
    if (std::any_of(
            snapshot.configurations.begin(),
            snapshot.configurations.end(),
            [](const BenchmarkConfiguration& configuration) {
                return !configuration.correctnessPassed;
            }))
    {
        throw std::invalid_argument(
            "Cannot save a baseline containing incorrect benchmark results.");
    }
    const auto found = std::find_if(
        store.baselines.begin(), store.baselines.end(),
        [&name](const PerformanceBaseline& baseline) {
            return baseline.name == name;
        });
    if (found != store.baselines.end())
    {
        throw std::invalid_argument(
            "Baseline already exists: " + name +
            "; choose a new name instead of overwriting history.");
    }
    store.baselines.push_back(
        PerformanceBaseline{name, currentUtcTimestamp(), std::move(snapshot)});
    validateStore(store);
}

RegressionReport compareBenchmarkSnapshots(
    const PerformanceBaseline& baseline,
    const BenchmarkSnapshot& current,
    const RegressionThresholds& thresholds)
{
    validateThresholds(thresholds);
    validateSnapshot(baseline.snapshot);
    validateSnapshot(current);
    if (baseline.snapshot.benchmark != current.benchmark)
    {
        throw std::invalid_argument(
            "Cannot compare different benchmark types: baseline is " +
            baseline.snapshot.benchmark + ", current is " + current.benchmark +
            ".");
    }
    RegressionReport report;
    report.baselineName = baseline.name;
    report.thresholds = thresholds;
    report.baselineMetadata = baseline.snapshot.metadata;
    report.currentMetadata = current.metadata;
    const std::string environmentDifference =
        metadataMismatch(report.baselineMetadata, report.currentMetadata);
    report.counterAvailability = current.configurations.front().counterStatus;

    std::map<std::string, const BenchmarkConfiguration*> baselineByIdentity;
    std::map<std::string, const BenchmarkConfiguration*> currentByIdentity;
    std::map<std::string, std::vector<const BenchmarkConfiguration*>>
        baselineByGroup;
    std::map<std::string, std::vector<const BenchmarkConfiguration*>>
        currentByGroup;
    for (const BenchmarkConfiguration& configuration :
         baseline.snapshot.configurations)
    {
        baselineByIdentity.emplace(configuration.identity, &configuration);
        baselineByGroup[configurationGroup(
            configuration.workload, configuration.implementation)]
            .push_back(&configuration);
    }
    for (const BenchmarkConfiguration& configuration :
         current.configurations)
    {
        currentByIdentity.emplace(configuration.identity, &configuration);
        currentByGroup[configurationGroup(
            configuration.workload, configuration.implementation)]
            .push_back(&configuration);
    }

    std::set<std::string> matchedCurrent;
    for (const BenchmarkConfiguration& base :
         baseline.snapshot.configurations)
    {
        RegressionComparison comparison;
        comparison.workload = base.workload;
        comparison.implementation = base.implementation;
        comparison.baselineMedianMilliseconds = base.medianMilliseconds;
        comparison.baselineSampleCount = base.sampleCount;
        comparison.counterProvider = base.counterProvider;
        comparison.counterStatus = base.counterStatus;
        const auto exact = currentByIdentity.find(base.identity);
        if (exact == currentByIdentity.end())
        {
            const auto group = currentByGroup.find(configurationGroup(
                base.workload, base.implementation));
            if (group != currentByGroup.end())
            {
                comparison.status = "CONFIGURATION_MISMATCH";
                comparison.explanation =
                    "A workload and implementation match exists, but its "
                    "shape/tile/kernel configuration differs; no comparison "
                    "was calculated.";
            }
            else
            {
                comparison.status = "MISSING_CURRENT";
                comparison.explanation =
                    "Baseline configuration is absent from the current run.";
            }
            report.comparisons.push_back(std::move(comparison));
            continue;
        }

        const BenchmarkConfiguration& now = *exact->second;
        matchedCurrent.insert(now.identity);
        comparison.currentMedianMilliseconds = now.medianMilliseconds;
        comparison.currentSampleCount = now.sampleCount;
        comparison.counterProvider = now.counterProvider;
        comparison.counterStatus = now.counterStatus;
        comparison.absoluteDifferenceMilliseconds =
            now.medianMilliseconds - base.medianMilliseconds;
        comparison.percentageChange =
            ((*comparison.absoluteDifferenceMilliseconds) /
             base.medianMilliseconds) *
            100.0;
        if (environmentDifference.empty())
        {
            comparison.thresholdPercent = thresholds.failurePercent;
        }
        if (!environmentDifference.empty())
        {
            comparison.status = "INCOMPATIBLE_ENVIRONMENT";
            comparison.explanation = environmentDifference +
                                     "; no latency comparison was made.";
            comparison.absoluteDifferenceMilliseconds.reset();
            comparison.percentageChange.reset();
        }
        else if (!base.correctnessPassed || !now.correctnessPassed)
        {
            comparison.status = "INCONCLUSIVE";
            comparison.explanation =
                "At least one benchmark configuration failed correctness.";
            comparison.absoluteDifferenceMilliseconds.reset();
            comparison.percentageChange.reset();
        }
        else if (base.counterProvider != now.counterProvider ||
                 base.counterStatus != now.counterStatus)
        {
            comparison.status = "INCOMPATIBLE_COUNTER_MODE";
            comparison.explanation =
                "Counter provider or availability differs between runs; "
                "no latency comparison was made.";
            comparison.absoluteDifferenceMilliseconds.reset();
            comparison.percentageChange.reset();
        }
        else if (base.sampleCount < thresholds.minimumSamples ||
                 now.sampleCount < thresholds.minimumSamples)
        {
            comparison.status = "INCONCLUSIVE";
            comparison.explanation =
                "Insufficient measured samples; minimum required is " +
                std::to_string(thresholds.minimumSamples) + ".";
        }
        else
        {
            const auto baseCv = coefficientOfVariation(base);
            const auto currentCv = coefficientOfVariation(now);
            if (!baseCv.has_value() || !currentCv.has_value() ||
                *baseCv > thresholds.maximumCoefficientOfVariation ||
                *currentCv > thresholds.maximumCoefficientOfVariation)
            {
                comparison.status = "INCONCLUSIVE";
                comparison.explanation =
                    "One or both measurements are unstable by the configured "
                    "coefficient-of-variation limit.";
            }
            else if (*comparison.percentageChange >=
                     thresholds.failurePercent)
            {
                comparison.status = "REGRESSION";
                comparison.thresholdPercent = thresholds.failurePercent;
                comparison.explanation =
                    "Median latency increased at least the failure threshold "
                    "and both runs passed the stability/sample checks. This "
                    "is a threshold-based result, not a statistical "
                    "significance claim.";
                report.hasFailure = true;
            }
            else if (*comparison.percentageChange >=
                     thresholds.warningPercent)
            {
                comparison.status = "WARNING";
                comparison.thresholdPercent = thresholds.warningPercent;
                comparison.explanation =
                    "Median latency increased at least the warning threshold "
                    "after the stability/sample checks.";
            }
            else if (*comparison.percentageChange < 0.0)
            {
                comparison.status = "IMPROVEMENT";
                comparison.explanation =
                    "Current median latency is lower than the baseline.";
            }
            else
            {
                comparison.status = "PASS";
                comparison.explanation =
                    "Median latency change is below the warning threshold.";
            }
        }
        report.comparisons.push_back(std::move(comparison));
    }

    for (const BenchmarkConfiguration& now : current.configurations)
    {
        if (matchedCurrent.find(now.identity) != matchedCurrent.end())
        {
            continue;
        }
        RegressionComparison comparison;
        comparison.workload = now.workload;
        comparison.implementation = now.implementation;
        comparison.currentMedianMilliseconds = now.medianMilliseconds;
        comparison.currentSampleCount = now.sampleCount;
        comparison.counterProvider = now.counterProvider;
        comparison.counterStatus = now.counterStatus;
        const auto group = baselineByGroup.find(configurationGroup(
            now.workload, now.implementation));
        comparison.status =
            group == baselineByGroup.end() ? "NEW_CONFIGURATION"
                                           : "CONFIGURATION_MISMATCH";
        comparison.explanation =
            group == baselineByGroup.end()
                ? "No corresponding baseline workload/implementation exists."
                : "A workload and implementation match exists, but its "
                  "shape/tile/kernel configuration differs; no comparison "
                  "was calculated.";
        report.comparisons.push_back(std::move(comparison));
    }
    return report;
}

std::string serializeBaselineStoreJson(const BaselineStore& store)
{
    validateStore(store);
    std::ostringstream output;
    output.imbue(std::locale::classic());
    output << "{\n  \"schema_version\": 1,\n  \"baselines\": [";
    for (std::size_t baselineIndex = 0;
         baselineIndex < store.baselines.size();
         ++baselineIndex)
    {
        const PerformanceBaseline& baseline = store.baselines[baselineIndex];
        output << (baselineIndex == 0 ? "\n    {" : ",\n    {")
               << "\"name\": " << escapeJson(baseline.name)
               << ", \"created_at_utc\": "
               << escapeJson(baseline.createdAtUtc)
               << ", \"snapshot\": {\"benchmark\": "
               << escapeJson(baseline.snapshot.benchmark)
               << ", \"metadata\": {"
               << serializeMetadataFields(baseline.snapshot.metadata)
               << "}, \"configurations\": [";
        for (std::size_t configIndex = 0;
             configIndex < baseline.snapshot.configurations.size();
             ++configIndex)
        {
            output << (configIndex == 0 ? "" : ",")
                   << serializeConfigurationJson(
                          baseline.snapshot.configurations[configIndex]);
        }
        output << "]}}";
    }
    if (!store.baselines.empty())
    {
        output << '\n' << "  ";
    }
    output << "]\n}\n";
    return output.str();
}

std::string serializeRegressionJson(const RegressionReport& report)
{
    std::ostringstream output;
    output.imbue(std::locale::classic());
    output << "{\n  \"baseline\": " << escapeJson(report.baselineName)
           << ",\n  \"thresholds\": {\"warning_percent\": "
           << numberText(report.thresholds.warningPercent)
           << ", \"failure_percent\": "
           << numberText(report.thresholds.failurePercent)
           << ", \"minimum_samples\": " << report.thresholds.minimumSamples
           << ", \"maximum_coefficient_of_variation\": "
           << numberText(report.thresholds.maximumCoefficientOfVariation)
           << "},\n  \"baseline_metadata\": {"
           << serializeMetadataFields(report.baselineMetadata)
           << "},\n  \"current_metadata\": {"
           << serializeMetadataFields(report.currentMetadata)
           << "},\n  \"counter_availability\": "
           << escapeJson(report.counterAvailability)
           << ",\n  \"has_failure\": "
           << (report.hasFailure ? "true" : "false")
           << ",\n  \"comparisons\": [";
    for (std::size_t index = 0; index < report.comparisons.size(); ++index)
    {
        output << (index == 0 ? "\n    " : ",\n    ")
               << serializeComparisonJson(report.comparisons[index]);
    }
    if (!report.comparisons.empty())
    {
        output << '\n';
    }
    output << "  ]\n}\n";
    return output.str();
}

std::string serializeRegressionCsv(const RegressionReport& report)
{
    std::ostringstream output;
    output.imbue(std::locale::classic());
    output << "baseline,workload,implementation,baseline_median_ms,"
              "current_median_ms,absolute_difference_ms,percentage_change,"
              "threshold_percent,baseline_sample_count,current_sample_count,"
              "status,baseline_os,current_os,baseline_cpu,current_cpu,"
              "baseline_compiler,current_compiler,baseline_build_type,"
              "current_build_type,counter_provider,counter_status,explanation\n";
    for (const RegressionComparison& comparison : report.comparisons)
    {
        output << escapeCsv(report.baselineName) << ','
               << escapeCsv(comparison.workload) << ','
               << escapeCsv(comparison.implementation) << ',';
        const auto writeCsvNumber = [&output](
                                        const std::optional<double>& number) {
            if (number.has_value() && std::isfinite(*number))
            {
                output << numberText(*number);
            }
        };
        writeCsvNumber(comparison.baselineMedianMilliseconds);
        output << ',';
        writeCsvNumber(comparison.currentMedianMilliseconds);
        output << ',';
        writeCsvNumber(comparison.absoluteDifferenceMilliseconds);
        output << ',';
        writeCsvNumber(comparison.percentageChange);
        output << ',';
        writeCsvNumber(comparison.thresholdPercent);
        output << ',' << comparison.baselineSampleCount << ','
               << comparison.currentSampleCount << ','
               << escapeCsv(comparison.status) << ','
               << escapeCsv(report.baselineMetadata.os) << ','
               << escapeCsv(report.currentMetadata.os) << ','
               << escapeCsv(report.baselineMetadata.cpu) << ','
               << escapeCsv(report.currentMetadata.cpu) << ','
               << escapeCsv(report.baselineMetadata.compiler) << ','
               << escapeCsv(report.currentMetadata.compiler) << ','
               << escapeCsv(report.baselineMetadata.buildType) << ','
               << escapeCsv(report.currentMetadata.buildType) << ','
               << escapeCsv(comparison.counterProvider) << ','
               << escapeCsv(comparison.counterStatus) << ','
               << escapeCsv(comparison.explanation) << '\n';
    }
    return output.str();
}
}
}
