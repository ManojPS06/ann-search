#include "brute_force.h"
#include <algorithm>

KNNResult BruteForce::query(const Vector& q, int k,
    std::function<float(const std::vector<float>&, const std::vector<float>&)> dist_fn) const {

    // Max-heap of size k: (distance, id)
    // We keep the k smallest distances seen so far
    std::priority_queue<Neighbor> heap;

    for (const auto& v : data_) {
        if (v.id == q.id) continue;
        float d = dist_fn(q.data, v.data);
        if ((int)heap.size() < k) {
            heap.push({d, v.id});
        } else if (d < heap.top().first) {
            heap.pop();
            heap.push({d, v.id});
        }
    }

    KNNResult result;
    result.reserve(heap.size());
    while (!heap.empty()) {
        result.push_back(heap.top());
        heap.pop();
    }
    std::sort(result.begin(), result.end());
    return result;
}

// Standalone test
#ifdef TEST_BRUTE
#include "utils/vector_io.h"
#include <iostream>
#include <chrono>

int main() {
    auto data = vector_io::generate_random(10000, 128);
    BruteForce bf(data);

    auto query = vector_io::generate_random(1, 128)[0];
    query.id = 99999;

    auto t0 = std::chrono::high_resolution_clock::now();
    auto result = bf.query(query, 10);
    auto t1 = std::chrono::high_resolution_clock::now();

    std::cout << "Brute-force k=10 on 10K x 128d vectors\n";
    std::cout << "Query time: "
              << std::chrono::duration_cast<std::chrono::microseconds>(t1-t0).count()
              << " us\n";
    std::cout << "Top-10 results:\n";
    for (auto& [d, id] : result)
        std::cout << "  id=" << id << " dist=" << d << "\n";
    return 0;
}
#endif
