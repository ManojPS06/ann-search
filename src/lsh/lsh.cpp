#include "lsh/lsh.h"
#include "utils/metrics.h"
#include <algorithm>
#include <unordered_set>
#include <queue>

LSH::LSH(const Dataset& data, const Config& cfg)
    : data_(data), cfg_(cfg), dim_(data.empty() ? 0 : data[0].dim()) {
    std::mt19937 rng(42);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    // Generate random projection vectors
    projections_.resize(cfg_.num_tables, std::vector<std::vector<float>>(cfg_.num_bits, std::vector<float>(dim_)));
    for (auto& table : projections_)
        for (auto& bit_vec : table)
            for (auto& x : bit_vec)
                x = gauss(rng);

    tables_.resize(cfg_.num_tables);
    build();
}

uint32_t LSH::hash(const std::vector<float>& v, int table) const {
    uint32_t code = 0;
    for (int b = 0; b < cfg_.num_bits; ++b) {
        float dot = 0.0f;
        for (size_t i = 0; i < dim_; ++i)
            dot += projections_[table][b][i] * v[i];
        if (dot >= 0) code |= (1u << b);
    }
    return code;
}

void LSH::build() {
    for (int t = 0; t < cfg_.num_tables; ++t)
        for (const auto& v : data_)
            tables_[t][hash(v.data, t)].push_back(v.id);
}

KNNResult LSH::query(const Vector& q, int k) const {
    std::unordered_set<uint32_t> candidates;
    for (int t = 0; t < cfg_.num_tables; ++t) {
        uint32_t code = hash(q.data, t);
        auto it = tables_[t].find(code);
        if (it != tables_[t].end())
            for (uint32_t id : it->second)
                candidates.insert(id);
    }

    // Re-rank candidates by exact distance
    std::priority_queue<Neighbor> heap;
    for (uint32_t id : candidates) {
        float d = metrics::l2(q.data, data_[id].data);
        if ((int)heap.size() < k) heap.push({d, id});
        else if (d < heap.top().first) { heap.pop(); heap.push({d, id}); }
    }

    KNNResult result;
    while (!heap.empty()) { result.push_back(heap.top()); heap.pop(); }
    std::sort(result.begin(), result.end());
    return result;
}
