#include <iostream>
#include <string>
#include <stdexcept>
#include "types.h"
#include "benchmark.h"
#include "utils/vector_io.h"

void print_usage() {
    std::cout << R"(
ANN Search Engine — Benchmark CLI
Usage:
  ann_bench [options]

Options:
  --n       <int>    Number of vectors to generate (default: 10000)
  --dim     <int>    Vector dimension (default: 128)
  --k       <int>    k for k-NN (default: 10)
  --queries <int>    Number of query vectors (default: 100)
  --output  <path>   CSV output path (default: results.csv)
  --help             Show this help

Example:
  ann_bench --n 50000 --dim 128 --k 10 --queries 200 --output bench.csv
)" << "\n";
}

int main(int argc, char* argv[]) {
    int n = 10000, dim = 128, k = 10, n_queries = 100;
    std::string output = "results.csv";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help") { print_usage(); return 0; }
        else if (arg == "--n"       && i+1 < argc) n        = std::stoi(argv[++i]);
        else if (arg == "--dim"     && i+1 < argc) dim      = std::stoi(argv[++i]);
        else if (arg == "--k"       && i+1 < argc) k        = std::stoi(argv[++i]);
        else if (arg == "--queries" && i+1 < argc) n_queries= std::stoi(argv[++i]);
        else if (arg == "--output"  && i+1 < argc) output   = argv[++i];
        else { std::cerr << "Unknown argument: " << arg << "\n"; return 1; }
    }

    std::cout << "=== ANN Search Benchmark ===\n";
    std::cout << "Dataset: " << n << " vectors, dim=" << dim << "\n";
    std::cout << "Queries: " << n_queries << ", k=" << k << "\n\n";

    std::cout << "Generating random dataset...\n";
    auto data    = vector_io::generate_random(n, dim);
    auto queries = vector_io::generate_random(n_queries, dim);
    // Give queries unique IDs outside dataset range
    for (auto& q : queries) q.id += n;

    auto results = run_benchmark(data, queries, k);
    print_results(results);
    save_results(output, results);
    std::cout << "Results saved to " << output << "\n";
    return 0;
}
