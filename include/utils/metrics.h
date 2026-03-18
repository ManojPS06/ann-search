#pragma once
#include <vector>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace metrics {

// Euclidean (L2) distance squared — avoids sqrt for comparisons
inline float l2_squared(const std::vector<float>& a, const std::vector<float>& b) {
    float sum = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        float d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
}

// Euclidean distance
inline float l2(const std::vector<float>& a, const std::vector<float>& b) {
    return std::sqrt(l2_squared(a, b));
}

// Cosine distance (1 - cosine_similarity)
inline float cosine(const std::vector<float>& a, const std::vector<float>& b) {
    float dot = 0.0f, na = 0.0f, nb = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += a[i] * b[i];
        na  += a[i] * a[i];
        nb  += b[i] * b[i];
    }
    if (na == 0.0f || nb == 0.0f) return 1.0f;
    return 1.0f - (dot / (std::sqrt(na) * std::sqrt(nb)));
}

// Inner product distance (negative dot product — used for MIPS)
inline float inner_product(const std::vector<float>& a, const std::vector<float>& b) {
    float dot = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) dot += a[i] * b[i];
    return -dot;
}

} // namespace metrics
