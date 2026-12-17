#pragma once

#include "experiment.hpp"
#include <cstdio>
#include <sstream>
#include <string>
#include <stdexcept>
#include <omp.h>
#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#elif defined(__linux__)
#  include <sched.h>
#endif

namespace study {
using Placement = std::array<int, threads>;

inline Placement parse_cpus(const std::string& s) {
    Placement ids{};
    if (s == "auto") {
        ids.fill(-1);
        return ids;
    }
    std::istringstream in(s);
    for (int i = 0; i < threads; ++i) {
        if ((i && in.get() != ',') || !(in >> ids[i]) || ids[i] < 0)
            throw std::invalid_argument("expected six nonnegative CPU IDs");
        for (int j = 0; j < i; ++j)
            if (ids[j] == ids[i]) throw std::invalid_argument("duplicate CPU ID");
    }
    if (in.peek() != EOF) throw std::invalid_argument("unexpected CPU list suffix");
    return ids;
}

// Affinity is opt-in and local to this process. Reject unsupported CPUs.
inline bool on_cpu(int id, bool bind) {
    if (id < 0) return true;
#if defined(_WIN32)
    if (id >= int(sizeof(DWORD_PTR) * 8)) return false;
    if (bind && !SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR(1) << id))
        return false;
    return int(GetCurrentProcessorNumber()) == id;
#elif defined(__linux__)
    if (id >= CPU_SETSIZE) return false;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(id, &set);
    if (bind && sched_setaffinity(0, sizeof(set), &set) != 0) return false;
    return sched_getcpu() == id;
#else
    return false;
#endif
}

inline void check_team(const Placement& cpus, bool bind) {
    int failed = 0;
    #pragma omp parallel num_threads(threads) reduction(+:failed)
    {
        if (omp_get_num_threads() != threads || !on_cpu(cpus[omp_get_thread_num()], bind))
            ++failed;
    }
    if (failed) throw std::runtime_error("OpenMP team or per-worker CPU placement mismatch");
}
} // namespace study
