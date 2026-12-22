#pragma once

#include <chrono>
#include <functional>
#include <string>

namespace cvxbiclustr {

/// Execution environment shared by the solvers.
///
/// Bundles the number of OpenMP threads, an optional logging sink and an optional
/// cooperative-cancellation hook (used by the Python bindings to honour Ctrl-C).
/// A context is meant to be used by one thread at a time.
class RuntimeContext {
public:
    using Logger = std::function<void(const std::string&)>;
    /// Called periodically from the solver loops; signals cancellation by throwing.
    using InterruptCheck = std::function<void()>;

    explicit RuntimeContext(int num_threads = 1, Logger logger = {}, InterruptCheck interrupt_check = {});

    [[nodiscard]] int num_threads() const noexcept { return num_threads_; }

    /// True when a logger is installed (i.e. verbose output was requested).
    [[nodiscard]] bool verbose() const noexcept { return static_cast<bool>(logger_); }

    /// Forwards `message` to the logger, if any.
    void log(const std::string& message) const;

    /// Runs the interrupt hook, at most once every `poll_interval`.
    void poll_interrupt() const;

    static constexpr std::chrono::milliseconds poll_interval{200};

private:
    int num_threads_;
    Logger logger_;
    InterruptCheck interrupt_check_;
    mutable std::chrono::steady_clock::time_point last_poll_;
};

}  // namespace cvxbiclustr
