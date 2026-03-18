cmake_minimum_required(VERSION 3.14)
project(ann_search VERSION 1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Release build optimizations
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native")

include_directories(include)

# Shared source files
set(COMMON_SOURCES
  src/utils/vector_io.cpp
  src/utils/metrics.cpp
)

# Main benchmark CLI
add_executable(ann_bench
  src/main.cpp
  src/kdtree/kdtree.cpp
  src/hnsw/hnsw.cpp
  src/lsh/lsh.cpp
  ${COMMON_SOURCES}
)

# Individual test targets
add_executable(test_brute   src/brute_force.cpp ${COMMON_SOURCES})
add_executable(test_kdtree  src/kdtree/kdtree.cpp src/kdtree/test_kdtree.cpp ${COMMON_SOURCES})
add_executable(test_hnsw    src/hnsw/hnsw.cpp src/hnsw/test_hnsw.cpp ${COMMON_SOURCES})

target_compile_options(ann_bench PRIVATE -Wall -Wextra)
