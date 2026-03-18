#pragma once
#include "types.h"
#include <memory>
#include <queue>

// Phase 2: K-D Tree for exact k-NN
// Build: O(n log n) | Query: O(log n) average, O(n) worst case
// Degrades in high dimensions — curse of dimensionality

struct KDNode {
    uint32_t vec_id;          // index into dataset
    int split_dim;            // dimension used to split
    float split_val;          // value at split dimension
    std::unique_ptr<KDNode> left;
    std::unique_ptr<KDNode> right;
};

class KDTree {
public:
    explicit KDTree(const Dataset& data);

    // k-NN query using best-first search with max-heap
    KNNResult query(const Vector& q, int k) const;

    // Return depth of tree (for analysis)
    int depth() const;

private:
    const Dataset& data_;
    std::unique_ptr<KDNode> root_;

    // Build recursively — median partitioning on highest-variance dimension
    std::unique_ptr<KDNode> build(std::vector<uint32_t>& ids, int depth);

    // Recursive search — prunes branches where closest possible point
    // is farther than current k-th nearest
    void search(const KDNode* node, const Vector& q,
                std::priority_queue<Neighbor>& heap, int k) const;

    int depth_helper(const KDNode* node) const;
};
