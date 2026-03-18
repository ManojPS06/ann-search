#pragma once
#include "types.h"
#include <vector>
#include <string>
#include <chrono>
#include <functional>

struct BenchResult {
    std::string method;
    int k;
    float recall_at_k;      // fraction of true k-NN found
    double avg_query_us;    // microseconds per query
    double build_ms;        // index build time in ms
    size_t index_size;      // approximate memory usage
};

// Compute Recall@k: fraction of true neighbors found in approximate result
float compute_recall(const KNNResult& true_knn, const KNNResult& approx_knn);

// Time a function and return elapsed microseconds
template<typename Fn>
double time_us(Fn&& fn) {
    auto t0 = std::chrono::high_resolution_clock::now();
    fn();
    auto t1 = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

// Run full benchmark suite and return results
std::vector<BenchResult> run_benchmark(
    const Dataset& data,
    const Dataset& queries,
    int k = 10
);

// Print results as formatted table to stdout
void print_results(const std::vector<BenchResult>& results);

// Save results as CSV
void save_results(const std::string& path, const std::vector<BenchResult>& results);
