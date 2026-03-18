#pragma once
#include "types.h"
#include <string>

namespace vector_io {

// Load vectors from a simple binary format:
// [uint32_t n_vectors][uint32_t dim][float data[n_vectors * dim]]
Dataset load_binary(const std::string& path);

// Save vectors to binary format
void save_binary(const std::string& path, const Dataset& data);

// Load/save fvecs format (standard ANN benchmark format)
// Each vector: [int32_t dim][float data[dim]]
Dataset load_fvecs(const std::string& path);

// Generate random float vectors for testing
Dataset generate_random(uint32_t n, uint32_t dim, float min_val = 0.0f, float max_val = 1.0f);

// Save benchmark results as CSV
void save_csv(const std::string& path,
              const std::vector<std::string>& headers,
              const std::vector<std::vector<std::string>>& rows);

} // namespace vector_io
