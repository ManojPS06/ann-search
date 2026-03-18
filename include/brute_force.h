#pragma once
#include "types.h"
#include "utils/metrics.h"
#include <queue>
#include <functional>

// Phase 1: Exact brute-force k-NN
// O(n * d) per query — baseline for recall measurement

class BruteForce {
public:
    explicit BruteForce(const Dataset& data) : data_(data) {}

    // Returns k nearest neighbors sorted by distance ascending
    KNNResult query(const Vector& q, int k,
                    std::function<float(const std::vector<float>&,
                                        const std::vector<float>&)> dist_fn
                    = metrics::l2) const;

private:
    const Dataset& data_;
};
