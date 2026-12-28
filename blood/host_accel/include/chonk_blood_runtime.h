#pragma once

#ifdef CHONKENGINE_HAVE_BLOOD_HOST

#include "chonk_blood.h"

namespace chonkengine::blood_host {

struct ThreadGuard {
    bool entered = false;

    ThreadGuard() noexcept { entered = (chonk_host_thread_enter() == 0); }
    ~ThreadGuard() noexcept {
        if (entered) {
            chonk_host_thread_leave();
        }
    }

    ThreadGuard(const ThreadGuard&)            = delete;
    ThreadGuard& operator=(const ThreadGuard&) = delete;
};

// Registers the calling foreign C++ thread once with the `chonk_host` Blood staticlib runtime
// and deregisters automatically on thread exit.
inline bool ensure_thread_registered() noexcept {
    thread_local ThreadGuard guard;
    return guard.entered;
}

}  // namespace chonkengine::blood_host

#endif  // CHONKENGINE_HAVE_BLOOD_HOST
