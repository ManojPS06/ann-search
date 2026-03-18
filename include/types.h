#pragma once
#include <vector>
#include <cstdint>
#include <string>
#include <utility>
#include <limits>

// A single float vector with an id
struct Vector {
    uint32_t id;
    std::vector<float> data;
    size_t dim() const { return data.size(); }
};

// A nearest-neighbor result: (distance, vector_id)
using Neighbor = std::pair<float, uint32_t>;

// Query result: k nearest neighbors sorted by distance ascending
using KNNResult = std::vector<Neighbor>;

// Dataset: collection of vectors
using Dataset = std::vector<Vector>;
