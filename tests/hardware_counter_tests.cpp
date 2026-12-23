#include "profiling/hardware_counters.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace
{
using namespace cachesense::profiling;

void check(bool condition, const std::string& message)
{
    if (!condition)
    {
        throw std::runtime_error("CHECK failed: " + message);
    }
}

CounterEventValue event(
    const std::string& name,
    std::uint64_t raw,
    double scaled)
{
    CounterEventValue value;
    value.name = name;
    value.available = true;
    value.rawValue = raw;
    value.scaledValue = scaled;
    value.status = "available";
    return value;
}

class FakeCounterSession final : public HardwareCounterSession
{
public:
    explicit FakeCounterSession(HardwareCounterMeasurement result)
        : result_(std::move(result))
    {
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
        if (!started_)
        {
            result_.status = "not_started";
        }
        return result_;
    }

    HardwareCounterAvailability availability_;

private:
    HardwareCounterMeasurement result_;
    bool started_ = false;
};

HardwareCounterMeasurement successfulMeasurement()
{
    HardwareCounterMeasurement measurement;
    measurement.provider = "fake_provider";
    measurement.status = "available";
    measurement.events = {
        event("cpu_cycles", 100, 100.0),
        event("instructions_retired", 250, 250.0),
        event("cache_references", 80, 80.0),
        event("cache_misses", 12, 12.0)};
    calculateDerivedCounterMetrics(measurement);
    return measurement;
}

void testProviderDetection()
{
    const HardwareCounterAvailability availability =
        detectHardwareCounters();
    check(!availability.provider.empty(), "provider name is reported");
    check(!availability.status.empty(), "provider status is reported");
    check(availability.events.size() == 6,
          "all requested event capabilities are enumerated");
    check(availability.available ==
              std::any_of(
                  availability.events.begin(),
                  availability.events.end(),
                  [](const CounterEventValue& eventValue) {
                      return eventValue.available;
                  }),
          "provider availability agrees with event availability");
    for (const CounterEventValue& eventValue : availability.events)
    {
        check(!eventValue.name.empty(), "event has a name");
        check(eventValue.status == "available" ||
                  eventValue.status == "unsupported" ||
                  eventValue.status == "permission_denied" ||
                  eventValue.status == "error",
              "capability status is explicit");
        check(!eventValue.rawValue.has_value(),
              "availability probing does not fabricate measurement values");
    }
}

void testDerivedMetrics()
{
    HardwareCounterMeasurement measurement = successfulMeasurement();
    check(measurement.ipc == std::optional<double>{2.5},
          "IPC uses retired instructions divided by cycles");
    check(measurement.cacheMissRate == std::optional<double>{0.15},
          "cache miss rate uses misses divided by references");

    measurement.events[0].scaledValue = 0.0;
    calculateDerivedCounterMetrics(measurement);
    check(!measurement.ipc.has_value(),
          "IPC omitted when cycle denominator is zero");
    check(measurement.cacheMissRate.has_value(),
          "independent cache metric remains available");

    measurement.events = {
        event("cpu_cycles", 20, 20.0),
        event("instructions_retired", 10, 10.0)};
    measurement.events[0].scaledValue =
        std::numeric_limits<double>::quiet_NaN();
    calculateDerivedCounterMetrics(measurement);
    check(!measurement.ipc.has_value(),
          "non-finite scaled values are rejected");

    measurement.events = {
        event("cache_references", 0, 0.0),
        event("cache_misses", 0, 0.0)};
    calculateDerivedCounterMetrics(measurement);
    check(!measurement.cacheMissRate.has_value(),
          "cache miss rate omitted with zero reference denominator");
}

void testUnavailableAndPermissionDenied()
{
    HardwareCounterMeasurement unavailable;
    unavailable.provider = "fake_provider";
    unavailable.status = "permission_denied";
    unavailable.error = "perf_event_open denied";
    CounterEventValue denied;
    denied.name = "cpu_cycles";
    denied.status = "permission_denied";
    denied.error = unavailable.error;
    unavailable.events.push_back(denied);

    FakeCounterSession session(unavailable);
    bool workloadExecuted = false;
    const HardwareCounterMeasurement measured = measureHardwareCounters(
        session, [&workloadExecuted] { workloadExecuted = true; });
    check(workloadExecuted,
          "benchmark work still executes when counters are denied");
    check(measured.status == "permission_denied",
          "permission error is preserved without throwing");
    check(measured.events.front().status == "permission_denied",
          "event-level permission status is retained");
    check(!measured.events.front().rawValue.has_value(),
          "denied event has no fabricated count");

    HardwareCounterMeasurement missing;
    missing.provider = "fake_provider";
    missing.status = "partial";
    CounterEventValue unsupported;
    unsupported.name = "branch_mispredictions";
    unsupported.status = "unsupported";
    unsupported.error = "not supported by test provider";
    missing.events.push_back(unsupported);
    calculateDerivedCounterMetrics(missing);
    check(!missing.ipc.has_value() && !missing.cacheMissRate.has_value(),
          "missing event pairs produce no derived metrics");

    FakeCounterSession unsupportedSession(missing);
    const HardwareCounterMeasurement unsupportedResult =
        measureHardwareCounters(unsupportedSession, [] {});
    check(unsupportedResult.events.front().status == "unsupported",
          "unsupported event status is retained");
    check(!unsupportedResult.events.front().rawValue.has_value(),
          "unsupported event has no raw count");
}

void testInvalidAndPartialValues()
{
    HardwareCounterMeasurement measurement;
    measurement.provider = "fake_provider";
    measurement.status = "partial";
    measurement.events = {
        event("cpu_cycles", 100, 100.0),
        event("instructions_retired", 250, 250.0)};
    measurement.events[1].available = false;
    measurement.events[1].rawValue.reset();
    measurement.events[1].scaledValue.reset();
    calculateDerivedCounterMetrics(measurement);
    check(!measurement.ipc.has_value(),
          "unavailable event value does not enter IPC");
}
}

int main()
{
    try
    {
        testProviderDetection();
        testDerivedMetrics();
        testUnavailableAndPermissionDenied();
        testInvalidAndPartialValues();
        std::cout << "All hardware counter tests passed.\n";
    }
    catch (const std::exception& exception)
    {
        std::cerr << exception.what() << '\n';
        return 1;
    }
    return 0;
}
