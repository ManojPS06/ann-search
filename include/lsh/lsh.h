#pragma once
#include "types.h"
#include <vector>
#include <unordered_map>
#include <random>

// Phase 3b: Locality Sensitive Hashing (LSH) for ANN
// Uses random projection hashing: h(x) = sign(r · x)
// Vectors with similar direction hash to the same bucket
// Multiple hash tables increase recall at the cost of memory

class LSH {
public:
    struct Config {
        int num_tables    = 10;   // L hash tables
        int num_bits      = 12;   // k bits per hash (2^k buckets per table)
    };

    LSH(const Dataset& data, const Config& cfg = {});

    // Approximate k-NN — returns candidates from matching buckets
    KNNResult query(const Vector& q, int k) const;

    float recall_estimate() const { return recall_; }

private:
    const Dataset& data_;
    Config cfg_;
    size_t dim_;
    float recall_ = 0.0f;

    // Random projection vectors: projections_[table][bit] = dim-d vector
    std::vector<std::vector<std::vector<float>>> projections_;

    // Hash tables: tables_[table][hash_code] = list of vector ids
    std::vector<std::unordered_map<uint32_t, std::vector<uint32_t>>> tables_;

    uint32_t hash(const std::vector<float>& v, int table) const;
    void build();
};
