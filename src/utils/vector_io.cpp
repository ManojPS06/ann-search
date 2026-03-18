#include "utils/vector_io.h"
#include <fstream>
#include <stdexcept>
#include <random>
#include <iostream>

namespace vector_io {

Dataset load_binary(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open: " + path);
    uint32_t n, dim;
    f.read(reinterpret_cast<char*>(&n), sizeof(n));
    f.read(reinterpret_cast<char*>(&dim), sizeof(dim));
    Dataset ds;
    ds.reserve(n);
    for (uint32_t i = 0; i < n; ++i) {
        Vector v;
        v.id = i;
        v.data.resize(dim);
        f.read(reinterpret_cast<char*>(v.data.data()), dim * sizeof(float));
        ds.push_back(std::move(v));
    }
    return ds;
}

void save_binary(const std::string& path, const Dataset& data) {
    if (data.empty()) return;
    std::ofstream f(path, std::ios::binary);
    uint32_t n = data.size(), dim = data[0].dim();
    f.write(reinterpret_cast<const char*>(&n), sizeof(n));
    f.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
    for (const auto& v : data)
        f.write(reinterpret_cast<const char*>(v.data.data()), dim * sizeof(float));
}

Dataset load_fvecs(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open: " + path);
    Dataset ds;
    uint32_t id = 0;
    while (f.peek() != EOF) {
        int32_t dim;
        f.read(reinterpret_cast<char*>(&dim), sizeof(dim));
        if (!f) break;
        Vector v;
        v.id = id++;
        v.data.resize(dim);
        f.read(reinterpret_cast<char*>(v.data.data()), dim * sizeof(float));
        ds.push_back(std::move(v));
    }
    return ds;
}

Dataset generate_random(uint32_t n, uint32_t dim, float min_val, float max_val) {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(min_val, max_val);
    Dataset ds;
    ds.reserve(n);
    for (uint32_t i = 0; i < n; ++i) {
        Vector v;
        v.id = i;
        v.data.resize(dim);
        for (auto& x : v.data) x = dist(rng);
        ds.push_back(std::move(v));
    }
    return ds;
}

void save_csv(const std::string& path,
              const std::vector<std::string>& headers,
              const std::vector<std::vector<std::string>>& rows) {
    std::ofstream f(path);
    for (size_t i = 0; i < headers.size(); ++i) {
        f << headers[i];
        if (i + 1 < headers.size()) f << ",";
    }
    f << "\n";
    for (const auto& row : rows) {
        for (size_t i = 0; i < row.size(); ++i) {
            f << row[i];
            if (i + 1 < row.size()) f << ",";
        }
        f << "\n";
    }
}

} // namespace vector_io
