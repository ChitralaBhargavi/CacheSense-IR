#ifndef CACHESENSE_PROFILING_HARDWARE_COUNTERS_H
#define CACHESENSE_PROFILING_HARDWARE_COUNTERS_H

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace cachesense
{
namespace profiling
{
struct CounterEventValue
{
    std::string name;
    std::string unit = "count";
    bool available = false;
    std::optional<std::uint64_t> rawValue;
    std::optional<double> scaledValue;
    std::optional<std::uint64_t> timeEnabledNanoseconds;
    std::optional<std::uint64_t> timeRunningNanoseconds;
    std::string status = "unsupported";
    std::string error;
};

struct HardwareCounterAvailability
{
    std::string provider;
    bool available = false;
    std::string status = "unavailable";
    std::string error;
    std::vector<CounterEventValue> events;
};

struct HardwareCounterMeasurement
{
    std::string provider = "not_requested";
    std::string status = "not_requested";
    std::vector<CounterEventValue> events;
    std::optional<double> ipc;
    std::optional<double> cacheMissRate;
    std::string error;
};

class HardwareCounterSession
{
public:
    virtual ~HardwareCounterSession() = default;
    virtual HardwareCounterAvailability availability() const = 0;
    virtual void start() = 0;
    virtual HardwareCounterMeasurement stop() = 0;
};

std::unique_ptr<HardwareCounterSession> createHardwareCounterSession();
HardwareCounterAvailability detectHardwareCounters();

HardwareCounterMeasurement measureHardwareCounters(
    HardwareCounterSession& session,
    const std::function<void()>& measuredWork);

void calculateDerivedCounterMetrics(
    HardwareCounterMeasurement& measurement);
}
}

#endif
