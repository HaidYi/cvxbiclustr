#include "cvxbiclustr/runtime.hpp"

#include <utility>

#include "cvxbiclustr/types.hpp"

namespace cvxbiclustr {

RuntimeContext::RuntimeContext(int num_threads, Logger logger, InterruptCheck interrupt_check)
    : num_threads_(num_threads),
      logger_(std::move(logger)),
      interrupt_check_(std::move(interrupt_check)),
      last_poll_(std::chrono::steady_clock::now()) {
    detail::require(num_threads >= 1, "num_threads must be at least 1");
}

void RuntimeContext::log(const std::string& message) const {
    if (logger_) {
        logger_(message);
    }
}

void RuntimeContext::poll_interrupt() const {
    if (!interrupt_check_) {
        return;
    }
    const auto now = std::chrono::steady_clock::now();
    if (now - last_poll_ >= poll_interval) {
        last_poll_ = now;
        interrupt_check_();
    }
}

}  // namespace cvxbiclustr
