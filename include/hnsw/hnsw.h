#pragma once
#include "types.h"
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <random>

// Phase 3: HNSW — Hierarchical Navigable Small World
//
// Key idea: Build a multi-layer proximity graph.
// Top layers are sparse long-range connections (highway).
// Bottom layer (layer 0) has dense local connections.
// Query: greedy search top-down, each layer narrows candidates.
//
// Parameters:
//   M            — max connections per node per layer (typically 16)
//   M0           — max connections at layer 0 (typically 2*M)
//   efConstruction — beam width during construction (typically 200)
//   ef           — beam width during search (>= k)

class HNSW {
public:
    struct Config {
        int M              = 16;
        int M0             = 32;   // 2 * M
        int ef_construction = 200;
        int max_layers     = 16;
    };

    explicit HNSW(const Config& cfg = {});

    // Insert all vectors from dataset
    void build(const Dataset& data);

    // Insert a single vector
    void insert(const Vector& v);

    // k-NN query with beam width ef (ef >= k for better recall)
    KNNResult query(const Vector& q, int k, int ef = 50) const;

    int num_layers() const { return (int)entry_layer_; }
    size_t size() const { return nodes_.size(); }

private:
    Config cfg_;
    int entry_point_ = -1;
    int entry_layer_ = 0;

    // Adjacency list: nodes_[id][layer] = list of neighbor ids
    std::vector<std::vector<std::vector<uint32_t>>> nodes_;
    std::vector<std::vector<float>> data_;

    std::mt19937 rng_;

    // Sample random layer for new node (exponential distribution)
    int random_layer();

    float dist(uint32_t a, uint32_t b) const;
    float dist_to_vec(const std::vector<float>& q, uint32_t b) const;

    // Greedy search from entry_point down to target_layer
    // Returns ef closest candidates
    std::vector<Neighbor> search_layer(const std::vector<float>& q,
                                        uint32_t ep, int ef, int layer) const;

    // Select M best neighbors using simple heuristic
    std::vector<uint32_t> select_neighbors(const std::vector<float>& q,
                                            const std::vector<Neighbor>& candidates,
                                            int M) const;
};
