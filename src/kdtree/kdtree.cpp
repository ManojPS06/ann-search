#include "kdtree/kdtree.h"
#include "utils/metrics.h"
#include <algorithm>
#include <numeric>
#include <cmath>

KDTree::KDTree(const Dataset& data) : data_(data) {
    std::vector<uint32_t> ids(data.size());
    std::iota(ids.begin(), ids.end(), 0);
    root_ = build(ids, 0);
}

std::unique_ptr<KDNode> KDTree::build(std::vector<uint32_t>& ids, int depth) {
    if (ids.empty()) return nullptr;

    size_t dim = data_[ids[0]].dim();

    // Choose split dimension: highest variance among current points
    int split_dim = depth % (int)dim;
    float max_var = -1.0f;
    for (size_t d = 0; d < dim; ++d) {
        float mean = 0.0f;
        for (uint32_t id : ids) mean += data_[id].data[d];
        mean /= ids.size();
        float var = 0.0f;
        for (uint32_t id : ids) {
            float diff = data_[id].data[d] - mean;
            var += diff * diff;
        }
        if (var > max_var) { max_var = var; split_dim = (int)d; }
    }

    // Median split on chosen dimension
    std::sort(ids.begin(), ids.end(), [&](uint32_t a, uint32_t b) {
        return data_[a].data[split_dim] < data_[b].data[split_dim];
    });

    size_t mid = ids.size() / 2;
    auto node = std::make_unique<KDNode>();
    node->vec_id    = ids[mid];
    node->split_dim = split_dim;
    node->split_val = data_[ids[mid]].data[split_dim];

    std::vector<uint32_t> left_ids(ids.begin(), ids.begin() + mid);
    std::vector<uint32_t> right_ids(ids.begin() + mid + 1, ids.end());

    node->left  = build(left_ids,  depth + 1);
    node->right = build(right_ids, depth + 1);
    return node;
}

void KDTree::search(const KDNode* node, const Vector& q,
                    std::priority_queue<Neighbor>& heap, int k) const {
    if (!node) return;

    const auto& vec = data_[node->vec_id];
    float d = metrics::l2(q.data, vec.data);

    if ((int)heap.size() < k) {
        heap.push({d, node->vec_id});
    } else if (d < heap.top().first) {
        heap.pop();
        heap.push({d, node->vec_id});
    }

    // Decide which subtree to explore first
    float diff = q.data[node->split_dim] - node->split_val;
    const KDNode* near  = diff <= 0 ? node->left.get()  : node->right.get();
    const KDNode* far   = diff <= 0 ? node->right.get() : node->left.get();

    search(near, q, heap, k);

    // Only explore far subtree if it could contain closer points
    float plane_dist = std::abs(diff);
    if ((int)heap.size() < k || plane_dist < heap.top().first) {
        search(far, q, heap, k);
    }
}

KNNResult KDTree::query(const Vector& q, int k) const {
    std::priority_queue<Neighbor> heap;
    search(root_.get(), q, heap, k);
    KNNResult result;
    while (!heap.empty()) { result.push_back(heap.top()); heap.pop(); }
    std::sort(result.begin(), result.end());
    return result;
}

int KDTree::depth_helper(const KDNode* node) const {
    if (!node) return 0;
    return 1 + std::max(depth_helper(node->left.get()), depth_helper(node->right.get()));
}
int KDTree::depth() const { return depth_helper(root_.get()); }
