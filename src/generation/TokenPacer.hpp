#pragma once

#include "utils/EnvUtils.hpp"

#include <chrono>
#include <thread>

namespace aila::generation {

// One clock per generation, shared by ordinary and speculative decode paths.
// The first accepted token and prefill never wait. A short burst can catch up
// after speculation, but an extended pause must not build unlimited credit.
class TokenPacer {
public:
    using Clock = std::chrono::steady_clock;

    TokenPacer() : TokenPacer(ConfiguredRate()) {}
    explicit TokenPacer(int rate)
        : period(rate > 0 ? std::chrono::nanoseconds(1000000000 / rate) : std::chrono::nanoseconds::zero()) {}

    Clock::time_point Deadline(Clock::time_point now) {
        if (period == Clock::duration::zero()) return now;
        if (next == Clock::time_point{} || next < now - 8 * period) next = now;
        const auto target = next;
        next += period;
        return target;
    }

    void Wait() {
        if (period == Clock::duration::zero()) return;
        const auto now = Clock::now();
        const auto target = Deadline(now);
        if (target > now) std::this_thread::sleep_until(target);
    }

private:
    static int ConfiguredRate() {
        static const int rate = aila::env::read_int("SERINA_TPS", 0);
        return rate;
    }
    Clock::duration period;
    Clock::time_point next{};
};

} // namespace aila::generation
