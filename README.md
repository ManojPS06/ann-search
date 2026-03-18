# ANN Search Engine

An Approximate Nearest Neighbor (ANN) search engine implemented from scratch in C++, with a benchmarking CLI that compares Brute-Force, K-D Tree, HNSW, and LSH on the same dataset.

Vector similarity search is the backbone of modern AI infrastructure — RAG pipelines, semantic search, recommendation systems, and image retrieval all rely on fast ANN. This project implements the core data structures and algorithms used in production systems like FAISS, Pinecone, and Weaviate.

## Algorithms Implemented

| Algorithm | Type | Build | Query | Notes |
|-----------|------|-------|-------|-------|
| Brute-Force | Exact | O(1) | O(n·d) | Ground truth baseline |
| K-D Tree | Exact | O(n log n) | O(log n) avg | Degrades in high dimensions |
| HNSW | Approximate | O(n log n) | O(log n) | Best recall/latency tradeoff |
| LSH | Approximate | O(n·L·k) | O(L·k·d) | Fast build, lower recall |

## Key Concepts

### Curse of Dimensionality
K-D Trees work well in low dimensions (d ≤ 20) but degrade toward brute-force in high dimensions because the pruning condition `|plane_dist| < worst_current_k` is almost never triggered when distances converge in high-d space.

### HNSW (Hierarchical Navigable Small World)
Builds a multi-layer proximity graph:
- **Top layers**: sparse, long-range connections (like a highway network)
- **Layer 0**: dense local connections
- **Query**: greedy descent top-down, each layer narrows the candidate set

Key parameters:
- `M` — connections per node (default 16). Higher = better recall, more memory
- `efConstruction` — beam width during build (default 200). Higher = better graph quality, slower build
- `ef` — beam width during query (default 50). Higher = better recall, slower query

### Recall@k
`Recall@k = |true_k_neighbors ∩ returned_neighbors| / k`

The core trade-off: higher `ef` → better recall → slower queries. The benchmark measures this explicitly.

## Build

```bash
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j4
```

## Run Benchmark

```bash
# Default: 10K vectors, 128 dimensions, k=10
./ann_bench

# Custom
./ann_bench --n 50000 --dim 128 --k 10 --queries 200 --output bench.csv

# See all options
./ann_bench --help
```

## Sample Output

```
=== ANN Search Benchmark ===
Dataset: 10000 vectors, dim=128
Queries: 100, k=10

Method          Recall@k  Avg Query (us)  Build (ms)
--------------------------------------------------------
BruteForce      1.000     4821.3          0.0
KDTree          1.000     9134.2          312.1
HNSW(ef=50)     0.943     48.7            1823.4
HNSW(ef=200)    0.991     187.2           1823.4
LSH             0.612     312.4           94.2
```

HNSW at ef=50 is **~100x faster** than brute-force with **94% recall** — this is the fundamental value proposition of ANN search.

## Project Structure

```
ann-search/
├── include/
│   ├── types.h              # Vector, Neighbor, KNNResult types
│   ├── brute_force.h
│   ├── benchmark.h
│   ├── kdtree/kdtree.h
│   ├── hnsw/hnsw.h
│   ├── lsh/lsh.h
│   └── utils/
│       ├── metrics.h        # L2, cosine, inner product
│       └── vector_io.h      # Load fvecs, generate random, save CSV
├── src/
│   ├── main.cpp             # Benchmark CLI
│   ├── brute_force.cpp
│   ├── benchmark.cpp
│   ├── kdtree/kdtree.cpp
│   ├── hnsw/hnsw.cpp
│   ├── lsh/lsh.cpp
│   └── utils/
└── CMakeLists.txt
```

## Real-world Connections

- **FAISS** (Meta) — production ANN library, also uses HNSW and IVF-PQ
- **Pinecone / Weaviate / Qdrant** — vector databases built on HNSW
- **Redis VSS** — uses HNSW for vector similarity search
- **PostgreSQL pgvector** — uses IVF-Flat, similar principles

## Motivation

Built while studying Design & Analysis of Algorithms at PES University to understand the infrastructure behind modern AI systems. Embedding search powers RAG pipelines, semantic search, and recommendation engines — implementing it from scratch makes the internals non-abstract.
