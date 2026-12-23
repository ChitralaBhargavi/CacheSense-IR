#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "profiling/hardware_counters.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <utility>

#if defined(__linux__)
#include <cerrno>
#include <cstring>
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace cachesense
{
namespace profiling
{
namespace
{
constexpr const char* kCounterNames[] = {
    "cpu_cycles",
    "instructions_retired",
    "cache_references",
    "cache_misses",
    "branch_instructions",
    "branch_mispredictions"};

HardwareCounterMeasurement measurementFromAvailability(
    const HardwareCounterAvailability& availability)
{
    HardwareCounterMeasurement result;
    result.provider = availability.provider;
    result.status = availability.status;
    result.events = availability.events;
    result.error = availability.error;
    return result;
}

void updateMeasurementStatus(HardwareCounterMeasurement& measurement)
{
    const std::size_t availableCount = static_cast<std::size_t>(
        std::count_if(
            measurement.events.begin(),
            measurement.events.end(),
            [](const CounterEventValue& event) {
                return event.available && event.rawValue.has_value();
            }));
    if (measurement.events.empty() || availableCount == 0)
    {
        measurement.status = "unavailable";
    }
    else if (availableCount == measurement.events.size())
    {
        measurement.status = "available";
    }
    else
    {
        measurement.status = "partial";
    }
}

class UnavailableCounterSession final : public HardwareCounterSession
{
public:
    UnavailableCounterSession(
        std::string provider,
        std::string reason,
        std::string eventStatus)
    {
        availability_.provider = std::move(provider);
        availability_.status = "unavailable";
        availability_.error = std::move(reason);
        for (const char* name : kCounterNames)
        {
            CounterEventValue event;
            event.name = name;
            event.status = eventStatus;
            event.error = availability_.error;
            availability_.events.push_back(std::move(event));
        }
    }

    HardwareCounterAvailability availability() const override
    {
        return availability_;
    }

    void start() override
    {
        started_ = true;
    }

    HardwareCounterMeasurement stop() override
    {
        HardwareCounterMeasurement result =
            measurementFromAvailability(availability_);
        result.status = started_ ? "unavailable" : "not_started";
        return result;
    }

private:
    HardwareCounterAvailability availability_;
    bool started_ = false;
};

#if defined(__linux__) && defined(__NR_perf_event_open)
struct PerfEventDefinition
{
    const char* name;
    std::uint64_t type;
    std::uint64_t config;
};

constexpr PerfEventDefinition kPerfEvents[] = {
    {"cpu_cycles", PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES},
    {"instructions_retired", PERF_TYPE_HARDWARE, PERF_COUNT_HW_INSTRUCTIONS},
    {"cache_references", PERF_TYPE_HARDWARE, PERF_COUNT_HW_CACHE_REFERENCES},
    {"cache_misses", PERF_TYPE_HARDWARE, PERF_COUNT_HW_CACHE_MISSES},
    {"branch_instructions", PERF_TYPE_HARDWARE, PERF_COUNT_HW_BRANCH_INSTRUCTIONS},
    {"branch_mispredictions", PERF_TYPE_HARDWARE, PERF_COUNT_HW_BRANCH_MISSES}};

struct PerfEventRead
{
    std::uint64_t value;
    std::uint64_t timeEnabled;
    std::uint64_t timeRunning;
};

int openPerfEvent(const perf_event_attr& attributes)
{
    return static_cast<int>(syscall(
        __NR_perf_event_open,
        &attributes,
        0,
        -1,
        -1,
        PERF_FLAG_FD_CLOEXEC));
}

std::string describeErrno(int errorNumber)
{
    std::ostringstream message;
    message << std::strerror(errorNumber) << " (errno " << errorNumber << ')';
    return message.str();
}

std::string classifyOpenError(int errorNumber)
{
    if (errorNumber == EACCES || errorNumber == EPERM)
    {
        return "permission_denied";
    }
    if (errorNumber == EINVAL || errorNumber == ENOENT ||
        errorNumber == EOPNOTSUPP)
    {
        return "unsupported";
    }
    return "error";
}

class LinuxPerfCounterSession final : public HardwareCounterSession
{
public:
    LinuxPerfCounterSession()
    {
        availability_.provider = "linux_perf_event_open";
        availability_.status = "unavailable";
        events_.reserve(sizeof(kPerfEvents) / sizeof(kPerfEvents[0]));
        availability_.events.reserve(
            sizeof(kPerfEvents) / sizeof(kPerfEvents[0]));

        for (const PerfEventDefinition& definition : kPerfEvents)
        {
            EventState state;
            state.metadata.name = definition.name;
            state.metadata.status = "unsupported";
            perf_event_attr attributes{};
            attributes.type = static_cast<std::uint32_t>(definition.type);
            attributes.size = sizeof(attributes);
            attributes.config = definition.config;
            attributes.disabled = 1;
            attributes.exclude_kernel = 1;
            attributes.exclude_hv = 1;
            attributes.read_format =
                PERF_FORMAT_TOTAL_TIME_ENABLED |
                PERF_FORMAT_TOTAL_TIME_RUNNING;
            state.fileDescriptor = openPerfEvent(attributes);
            if (state.fileDescriptor >= 0)
            {
                state.metadata.available = true;
                state.metadata.status = "available";
                availability_.available = true;
            }
            else
            {
                const int errorNumber = errno;
                state.metadata.status = classifyOpenError(errorNumber);
                state.metadata.error = describeErrno(errorNumber);
                if (!availability_.error.empty())
                {
                    availability_.error += "; ";
                }
                availability_.error +=
                    state.metadata.name + ": " + state.metadata.error;
                if (state.metadata.status == "permission_denied")
                {
                    availability_.status = "permission_denied";
                }
            }
            events_.push_back(std::move(state));
        }

        const std::size_t supportedCount = static_cast<std::size_t>(
            std::count_if(
                events_.begin(),
                events_.end(),
                [](const EventState& event) {
                    return event.metadata.available;
                }));
        if (supportedCount == events_.size())
        {
            availability_.status = "available";
        }
        else if (supportedCount != 0)
        {
            availability_.status = "partial";
        }
        else if (availability_.status != "permission_denied")
        {
            availability_.status = "unavailable";
        }
        for (const EventState& event : events_)
        {
            availability_.events.push_back(event.metadata);
        }
    }

    ~LinuxPerfCounterSession() override
    {
        for (EventState& event : events_)
        {
            if (event.fileDescriptor >= 0)
            {
                if (event.enabled)
                {
                    static_cast<void>(
                        ioctl(event.fileDescriptor, PERF_EVENT_IOC_DISABLE, 0));
                }
                static_cast<void>(close(event.fileDescriptor));
            }
        }
    }

    HardwareCounterAvailability availability() const override
    {
        return availability_;
    }

    void start() override
    {
        started_ = true;
        for (EventState& event : events_)
        {
            if (event.fileDescriptor < 0)
            {
                continue;
            }
            if (ioctl(event.fileDescriptor, PERF_EVENT_IOC_RESET, 0) != 0 ||
                ioctl(event.fileDescriptor, PERF_EVENT_IOC_ENABLE, 0) != 0)
            {
                const int errorNumber = errno;
                event.metadata.available = false;
                event.metadata.status = classifyOpenError(errorNumber);
                event.metadata.error = describeErrno(errorNumber);
                static_cast<void>(close(event.fileDescriptor));
                event.fileDescriptor = -1;
                event.enabled = false;
            }
            else
            {
                event.enabled = true;
            }
        }
    }

    HardwareCounterMeasurement stop() override
    {
        HardwareCounterMeasurement result;
        result.provider = availability_.provider;
        result.events.reserve(events_.size());
        if (!started_)
        {
            result.status = "not_started";
            result.error = "Counter measurement was stopped before it started.";
            for (const EventState& event : events_)
            {
                CounterEventValue metadata = event.metadata;
                metadata.available = false;
                metadata.status = "not_started";
                metadata.error = result.error;
                result.events.push_back(std::move(metadata));
            }
            return result;
        }

        for (EventState& event : events_)
        {
            CounterEventValue value = event.metadata;
            if (event.fileDescriptor < 0 || !event.enabled)
            {
                value.available = false;
                if (value.error.empty())
                {
                    value.status = "unavailable";
                }
                result.events.push_back(std::move(value));
                continue;
            }

            if (ioctl(
                    event.fileDescriptor, PERF_EVENT_IOC_DISABLE, 0) != 0)
            {
                value.available = false;
                value.status = "error";
                value.error = describeErrno(errno);
                event.enabled = false;
                result.events.push_back(std::move(value));
                continue;
            }
            event.enabled = false;

            PerfEventRead readResult{};
            const ssize_t bytesRead =
                read(event.fileDescriptor, &readResult, sizeof(readResult));
            if (bytesRead != static_cast<ssize_t>(sizeof(readResult)))
            {
                value.available = false;
                value.status = "error";
                value.error = bytesRead < 0
                                  ? describeErrno(errno)
                                  : "perf_event read returned an incomplete value.";
                result.events.push_back(std::move(value));
                continue;
            }
            if (readResult.timeRunning == 0)
            {
                value.available = false;
                value.status = "invalid_value";
                value.error =
                    "Counter was not scheduled; scaled count is unavailable.";
                result.events.push_back(std::move(value));
                continue;
            }
            const long double scaled =
                static_cast<long double>(readResult.value) *
                static_cast<long double>(readResult.timeEnabled) /
                static_cast<long double>(readResult.timeRunning);
            if (!std::isfinite(scaled) || scaled < 0.0L ||
                scaled >
                    static_cast<long double>(
                        std::numeric_limits<double>::max()))
            {
                value.available = false;
                value.status = "invalid_value";
                value.error = "Counter scaling produced an invalid value.";
                result.events.push_back(std::move(value));
                continue;
            }

            value.available = true;
            value.rawValue = readResult.value;
            value.scaledValue = static_cast<double>(scaled);
            value.timeEnabledNanoseconds = readResult.timeEnabled;
            value.timeRunningNanoseconds = readResult.timeRunning;
            value.status = "available";
            result.events.push_back(std::move(value));
        }
        updateMeasurementStatus(result);
        if (result.status != "available" && !availability_.error.empty())
        {
            result.error = availability_.error;
        }
        calculateDerivedCounterMetrics(result);
        return result;
    }

private:
    struct EventState
    {
        int fileDescriptor = -1;
        bool enabled = false;
        CounterEventValue metadata;
    };

    HardwareCounterAvailability availability_;
    std::vector<EventState> events_;
    bool started_ = false;
};
#endif

std::optional<double> usableCounterValue(const CounterEventValue& event)
{
    if (!event.rawValue.has_value() || !event.available)
    {
        return std::nullopt;
    }
    const double value = event.scaledValue.value_or(
        static_cast<double>(*event.rawValue));
    if (!std::isfinite(value) || value < 0.0)
    {
        return std::nullopt;
    }
    return value;
}
}

std::unique_ptr<HardwareCounterSession> createHardwareCounterSession()
{
#if defined(__linux__) && defined(__NR_perf_event_open)
    return std::make_unique<LinuxPerfCounterSession>();
#elif defined(__linux__)
    return std::make_unique<UnavailableCounterSession>(
        "linux_perf_event_open",
        "This Linux architecture does not expose the perf_event_open syscall "
        "number required by this build.",
        "unsupported");
#elif defined(_WIN32)
    return std::make_unique<UnavailableCounterSession>(
        "windows_etw_unverified",
        "ETW/WPR/xperf are present on Windows, but this build does not "
        "configure or validate per-workload PMU events. OS frequency and "
        "utilization counters are not substitutes for hardware events.",
        "unsupported");
#else
    return std::make_unique<UnavailableCounterSession>(
        "unsupported_platform",
        "No hardware counter provider is implemented for this platform.",
        "unsupported");
#endif
}

HardwareCounterAvailability detectHardwareCounters()
{
    return createHardwareCounterSession()->availability();
}

HardwareCounterMeasurement measureHardwareCounters(
    HardwareCounterSession& session,
    const std::function<void()>& measuredWork)
{
    session.start();
    measuredWork();
    return session.stop();
}

void calculateDerivedCounterMetrics(
    HardwareCounterMeasurement& measurement)
{
    measurement.ipc.reset();
    measurement.cacheMissRate.reset();
    const CounterEventValue* cycles = nullptr;
    const CounterEventValue* instructions = nullptr;
    const CounterEventValue* references = nullptr;
    const CounterEventValue* misses = nullptr;
    for (const CounterEventValue& event : measurement.events)
    {
        if (event.name == "cpu_cycles")
        {
            cycles = &event;
        }
        else if (event.name == "instructions_retired")
        {
            instructions = &event;
        }
        else if (event.name == "cache_references")
        {
            references = &event;
        }
        else if (event.name == "cache_misses")
        {
            misses = &event;
        }
    }

    if (cycles != nullptr && instructions != nullptr)
    {
        const auto cycleValue = usableCounterValue(*cycles);
        const auto instructionValue = usableCounterValue(*instructions);
        if (cycleValue.has_value() && instructionValue.has_value() &&
            *cycleValue > 0.0)
        {
            const double ipc = *instructionValue / *cycleValue;
            if (std::isfinite(ipc) && ipc >= 0.0)
            {
                measurement.ipc = ipc;
            }
        }
    }
    if (references != nullptr && misses != nullptr)
    {
        const auto referenceValue = usableCounterValue(*references);
        const auto missValue = usableCounterValue(*misses);
        if (referenceValue.has_value() && missValue.has_value() &&
            *referenceValue > 0.0)
        {
            const double missRate = *missValue / *referenceValue;
            if (std::isfinite(missRate) && missRate >= 0.0)
            {
                measurement.cacheMissRate = missRate;
            }
        }
    }
}
}
}
