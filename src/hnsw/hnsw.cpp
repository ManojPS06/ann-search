#include "hnsw/hnsw.h"
#include "utils/metrics.h"
#include <queue>
#include <algorithm>
#include <cmath>
#include <stdexcept>

HNSW::HNSW(const Config& cfg) : cfg_(cfg), rng_(42) {}

float HNSW::dist(uint32_t a, uint32_t b) const {
    return metrics::l2(data_[a], data_[b]);
}

float HNSW::dist_to_vec(const std::vector<float>& q, uint32_t b) const {
    return metrics::l2(q, data_[b]);
}

int HNSW::random_layer() {
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    double ml = 1.0 / std::log(cfg_.M);
    return std::min((int)(-std::log(uni(rng_)) * ml), cfg_.max_layers - 1);
}

void HNSW::build(const Dataset& data) {
    for (const auto& v : data) insert(v);
}

void HNSW::insert(const Vector& v) {
    uint32_t id = (uint32_t)data_.size();
    data_.push_back(v.data);

    int node_layer = random_layer();
    // Ensure nodes_ is large enough
    nodes_.push_back(std::vector<std::vector<uint32_t>>(node_layer + 1));

    if (entry_point_ == -1) {
        entry_point_ = 0;
        entry_layer_ = node_layer;
        return;
    }

    uint32_t ep = (uint32_t)entry_point_;
    int top = entry_layer_;

    // Phase 1: from top layer down to node_layer+1, ef=1 (greedy descent)
    for (int layer = top; layer > node_layer; --layer) {
        auto candidates = search_layer(v.data, ep, 1, layer);
        if (!candidates.empty()) ep = candidates[0].second;
    }

    // Phase 2: from min(node_layer, top) down to 0, ef=efConstruction
    for (int layer = std::min(node_layer, top); layer >= 0; --layer) {
        auto candidates = search_layer(v.data, ep, cfg_.ef_construction, layer);
        int M = (layer == 0) ? cfg_.M0 : cfg_.M;
        auto neighbors = select_neighbors(v.data, candidates, M);

        nodes_[id][layer] = neighbors;

        // Add back-links, trimming to M if needed
        for (uint32_t nb : neighbors) {
            if (layer >= (int)nodes_[nb].size()) continue;
            auto& nb_links = nodes_[nb][layer];
            nb_links.push_back(id);
            if ((int)nb_links.size() > M) {
                // Trim: keep M closest
                std::vector<Neighbor> cands;
                for (uint32_t x : nb_links)
                    cands.push_back({dist(nb, x), x});
                auto kept = select_neighbors(data_[nb], cands, M);
                nb_links = kept;
            }
        }

        if (!candidates.empty()) ep = candidates[0].second;
    }

    if (node_layer > entry_layer_) {
        entry_point_ = (int)id;
        entry_layer_ = node_layer;
    }
}

std::vector<Neighbor> HNSW::search_layer(const std::vector<float>& q,
                                          uint32_t ep, int ef, int layer) const {
    std::unordered_set<uint32_t> visited;
    // candidates: min-heap (closest first for exploration)
    std::priority_queue<Neighbor, std::vector<Neighbor>, std::greater<Neighbor>> candidates;
    // result: max-heap (farthest first so we can pop worst easily)
    std::priority_queue<Neighbor> result;

    float d_ep = dist_to_vec(q, ep);
    candidates.push({d_ep, ep});
    result.push({d_ep, ep});
    visited.insert(ep);

    while (!candidates.empty()) {
        auto [d_c, c] = candidates.top();
        candidates.pop();

        // If closest candidate is farther than farthest in result, stop
        if (d_c > result.top().first && (int)result.size() >= ef) break;

        if (layer >= (int)nodes_[c].size()) continue;
        for (uint32_t nb : nodes_[c][layer]) {
            if (visited.count(nb)) continue;
            visited.insert(nb);
            float d_nb = dist_to_vec(q, nb);
            if ((int)result.size() < ef || d_nb < result.top().first) {
                candidates.push({d_nb, nb});
                result.push({d_nb, nb});
                if ((int)result.size() > ef) result.pop();
            }
        }
    }

    std::vector<Neighbor> out;
    while (!result.empty()) { out.push_back(result.top()); result.pop(); }
    std::sort(out.begin(), out.end());
    return out;
}

std::vector<uint32_t> HNSW::select_neighbors(const std::vector<float>& q,
                                               const std::vector<Neighbor>& candidates,
                                               int M) const {
    // Simple greedy: take M closest
    auto sorted = candidates;
    std::sort(sorted.begin(), sorted.end());
    std::vector<uint32_t> result;
    for (int i = 0; i < std::min(M, (int)sorted.size()); ++i)
        result.push_back(sorted[i].second);
    return result;
}

KNNResult HNSW::query(const Vector& q, int k, int ef) const {
    if (entry_point_ == -1) return {};
    ef = std::max(ef, k);

    uint32_t ep = (uint32_t)entry_point_;

    // Greedy descent from top layer to layer 1
    for (int layer = entry_layer_; layer > 0; --layer) {
        auto cands = search_layer(q.data, ep, 1, layer);
        if (!cands.empty()) ep = cands[0].second;
    }

    // Full beam search at layer 0
    auto candidates = search_layer(q.data, ep, ef, 0);

    KNNResult result;
    for (int i = 0; i < std::min(k, (int)candidates.size()); ++i)
        result.push_back(candidates[i]);
    return result;
}
