#include "benchmark.h"
#include "brute_force.h"
#include "kdtree/kdtree.h"
#include "hnsw/hnsw.h"
#include "lsh/lsh.h"
#include "utils/vector_io.h"
#include <iostream>
#include <iomanip>
#include <unordered_set>
#include <numeric>

float compute_recall(const KNNResult& true_knn, const KNNResult& approx_knn) {
    std::unordered_set<uint32_t> true_ids;
    for (auto& [d, id] : true_knn) true_ids.insert(id);
    int hits = 0;
    for (auto& [d, id] : approx_knn)
        if (true_ids.count(id)) hits++;
    return true_knn.empty() ? 0.0f : (float)hits / true_knn.size();
}

std::vector<BenchResult> run_benchmark(const Dataset& data, const Dataset& queries, int k) {
    std::vector<BenchResult> results;
    int n_queries = (int)queries.size();

    // ── Ground truth (brute force) ─────────────────────────
    std::cout << "Computing ground truth...\n";
    BruteForce bf(data);
    std::vector<KNNResult> ground_truth(n_queries);
    double bf_build = 0.0;
    double bf_total = time_us([&]{
        for (int i = 0; i < n_queries; ++i)
            ground_truth[i] = bf.query(queries[i], k);
    });
    results.push_back({"BruteForce", k, 1.0f, bf_total / n_queries, bf_build, 0});

    // ── K-D Tree ───────────────────────────────────────────
    std::cout << "Building K-D Tree...\n";
    std::unique_ptr<KDTree> kd;
    double kd_build = time_us([&]{ kd = std::make_unique<KDTree>(data); });
    double kd_total = 0.0;
    float kd_recall = 0.0f;
    for (int i = 0; i < n_queries; ++i) {
        KNNResult res;
        kd_total += time_us([&]{ res = kd->query(queries[i], k); });
        kd_recall += compute_recall(ground_truth[i], res);
    }
    results.push_back({"KDTree", k, kd_recall / n_queries, kd_total / n_queries, kd_build / 1000.0, 0});

    // ── HNSW ──────────────────────────────────────────────
    std::cout << "Building HNSW...\n";
    std::unique_ptr<HNSW> hnsw;
    double hnsw_build = time_us([&]{
        hnsw = std::make_unique<HNSW>();
        hnsw->build(data);
    });
    double hnsw_total = 0.0;
    float hnsw_recall = 0.0f;
    for (int i = 0; i < n_queries; ++i) {
        KNNResult res;
        hnsw_total += time_us([&]{ res = hnsw->query(queries[i], k, 50); });
        hnsw_recall += compute_recall(ground_truth[i], res);
    }
    results.push_back({"HNSW(ef=50)", k, hnsw_recall / n_queries, hnsw_total / n_queries, hnsw_build / 1000.0, 0});

    // ── HNSW high recall ──────────────────────────────────
    double hnsw2_total = 0.0;
    float hnsw2_recall = 0.0f;
    for (int i = 0; i < n_queries; ++i) {
        KNNResult res;
        hnsw2_total += time_us([&]{ res = hnsw->query(queries[i], k, 200); });
        hnsw2_recall += compute_recall(ground_truth[i], res);
    }
    results.push_back({"HNSW(ef=200)", k, hnsw2_recall / n_queries, hnsw2_total / n_queries, hnsw_build / 1000.0, 0});

    // ── LSH ───────────────────────────────────────────────
    std::cout << "Building LSH...\n";
    std::unique_ptr<LSH> lsh;
    double lsh_build = time_us([&]{ lsh = std::make_unique<LSH>(data); });
    double lsh_total = 0.0;
    float lsh_recall = 0.0f;
    for (int i = 0; i < n_queries; ++i) {
        KNNResult res;
        lsh_total += time_us([&]{ res = lsh->query(queries[i], k); });
        lsh_recall += compute_recall(ground_truth[i], res);
    }
    results.push_back({"LSH", k, lsh_recall / n_queries, lsh_total / n_queries, lsh_build / 1000.0, 0});

    return results;
}

void print_results(const std::vector<BenchResult>& results) {
    std::cout << "\n";
    std::cout << std::left
              << std::setw(16) << "Method"
              << std::setw(10) << "Recall@k"
              << std::setw(16) << "Avg Query (us)"
              << std::setw(14) << "Build (ms)"
              << "\n";
    std::cout << std::string(56, '-') << "\n";
    for (const auto& r : results) {
        std::cout << std::left
                  << std::setw(16) << r.method
                  << std::setw(10) << std::fixed << std::setprecision(3) << r.recall_at_k
                  << std::setw(16) << std::fixed << std::setprecision(1) << r.avg_query_us
                  << std::setw(14) << std::fixed << std::setprecision(1) << r.build_ms
                  << "\n";
    }
    std::cout << "\n";
}

void save_results(const std::string& path, const std::vector<BenchResult>& results) {
    std::vector<std::string> headers = {"method", "recall_at_k", "avg_query_us", "build_ms"};
    std::vector<std::vector<std::string>> rows;
    for (const auto& r : results) {
        rows.push_back({
            r.method,
            std::to_string(r.recall_at_k),
            std::to_string(r.avg_query_us),
            std::to_string(r.build_ms)
        });
    }
    vector_io::save_csv(path, headers, rows);
}
