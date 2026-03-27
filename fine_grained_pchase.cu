#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                          \
    do {                                                                          \
        cudaError_t err__ = (call);                                               \
        if (err__ != cudaSuccess) {                                               \
            std::cerr << "CUDA error: " << cudaGetErrorString(err__)              \
                      << " at " << __FILE__ << ":" << __LINE__ << "\n";           \
            std::exit(EXIT_FAILURE);                                              \
        }                                                                         \
    } while (0)

struct Config {
    int assumed_cache_bytes = 20 * 1024;
    int stride_bytes = 4;
    int iterations = 10000;
    int warmup_rounds = 8;
    int miss_latency_threshold = 90;
    int capacity_scan_back_bytes = 2 * 1024;
    int capacity_scan_forward_bytes = 2 * 1024;
    int cacheline_scan_extra_bytes = 2 * 1024;
};

struct RunSummary {
    int n_bytes = 0;
    int n_elements = 0;
    int long_latency_count = 0;
    double long_latency_ratio = 0.0;
    double avg_latency = 0.0;
    unsigned int min_latency = 0;
    unsigned int max_latency = 0;
    std::vector<unsigned int> indices;
    std::vector<unsigned int> latencies;
};

struct ScanRow {
    int n_bytes = 0;
    int n_elements = 0;
    int long_latency_count = 0;
    double long_latency_ratio = 0.0;
    double avg_latency = 0.0;
    unsigned int min_latency = 0;
    unsigned int max_latency = 0;
};

__device__ __forceinline__ int load_cached_int(const int* addr) {
#if defined(__CUDA_ARCH__)
    int value;
    asm volatile("ld.global.ca.s32 %0, [%1];" : "=r"(value) : "l"(addr));
    return value;
#else
    return *addr;
#endif
}

__global__ void fine_grained_pchase_kernel(const int* __restrict__ next_index,
                                           int warmup_steps,
                                           int iterations,
                                           unsigned int* out_index,
                                           unsigned int* out_latency) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }

    extern __shared__ unsigned int s_data[];
    unsigned int* s_tvalue = s_data;
    unsigned int* s_index = &s_data[iterations];

    int j = 0;

#pragma unroll 1
    for (int i = 0; i < warmup_steps; ++i) {
        j = load_cached_int(next_index + j);
    }

#pragma unroll 1
    for (int it = 0; it < iterations; ++it) {
        const unsigned int start_time = clock();
        j = load_cached_int(next_index + j);
        s_index[it] = static_cast<unsigned int>(j);
        const unsigned int end_time = clock();
        s_tvalue[it] = end_time - start_time;
    }

#pragma unroll 1
    for (int it = 0; it < iterations; ++it) {
        out_index[it] = s_index[it];
        out_latency[it] = s_tvalue[it];
    }
}

int align_to_stride(int value, int stride_bytes) {
    if (value <= 0) {
        return stride_bytes;
    }
    const int remainder = value % stride_bytes;
    return remainder == 0 ? value : value + (stride_bytes - remainder);
}

void build_stride_ring(std::vector<int>& next_index, int stride_elements) {
    const int n = static_cast<int>(next_index.size());
    for (int i = 0; i < n; ++i) {
        next_index[i] = (i + stride_elements) % n;
    }
}

RunSummary run_pointer_chase(const Config& cfg, int n_bytes, bool capture_indices) {
    const int n_elements = n_bytes / static_cast<int>(sizeof(int));
    const int stride_elements = cfg.stride_bytes / static_cast<int>(sizeof(int));
    const int warmup_steps = cfg.warmup_rounds * n_elements;

    std::vector<int> h_next_index(n_elements);
    build_stride_ring(h_next_index, stride_elements);

    int* d_next_index = nullptr;
    unsigned int* d_index = nullptr;
    unsigned int* d_latency = nullptr;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    const size_t shared_bytes =
        2ULL * static_cast<size_t>(cfg.iterations) * sizeof(unsigned int);
    const size_t max_dynamic_shared_bytes =
        static_cast<size_t>(prop.sharedMemPerBlockOptin > 0
                                ? prop.sharedMemPerBlockOptin
                                : prop.sharedMemPerBlock);
    if (shared_bytes > max_dynamic_shared_bytes) {
        std::cerr << "Requested shared-memory log buffer is too large: "
                  << shared_bytes << " bytes required, but only "
                  << max_dynamic_shared_bytes
                  << " bytes are available per block on this GPU.\n";
        std::cerr << "Reduce iterations or switch back to global-memory logging.\n";
        std::exit(EXIT_FAILURE);
    }

    CUDA_CHECK(cudaMalloc(&d_next_index, n_bytes));
    CUDA_CHECK(cudaMalloc(&d_index, cfg.iterations * sizeof(unsigned int)));
    CUDA_CHECK(cudaMalloc(&d_latency, cfg.iterations * sizeof(unsigned int)));
    CUDA_CHECK(cudaMemcpy(d_next_index,
                          h_next_index.data(),
                          n_bytes,
                          cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaFuncSetCacheConfig(fine_grained_pchase_kernel, cudaFuncCachePreferL1));
    CUDA_CHECK(cudaFuncSetAttribute(fine_grained_pchase_kernel,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(shared_bytes)));

    fine_grained_pchase_kernel<<<1, 1, shared_bytes>>>(d_next_index,
                                                       warmup_steps,
                                                       cfg.iterations,
                                                       d_index,
                                                       d_latency);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<unsigned int> h_latency(cfg.iterations);
    CUDA_CHECK(cudaMemcpy(h_latency.data(),
                          d_latency,
                          cfg.iterations * sizeof(unsigned int),
                          cudaMemcpyDeviceToHost));

    std::vector<unsigned int> h_index;
    if (capture_indices) {
        h_index.resize(cfg.iterations);
        CUDA_CHECK(cudaMemcpy(h_index.data(),
                              d_index,
                              cfg.iterations * sizeof(unsigned int),
                              cudaMemcpyDeviceToHost));
    }

    CUDA_CHECK(cudaFree(d_next_index));
    CUDA_CHECK(cudaFree(d_index));
    CUDA_CHECK(cudaFree(d_latency));

    RunSummary summary;
    summary.n_bytes = n_bytes;
    summary.n_elements = n_elements;
    summary.min_latency = std::numeric_limits<unsigned int>::max();
    summary.max_latency = 0;

    unsigned long long total_latency = 0;
    for (unsigned int latency : h_latency) {
        total_latency += latency;
        summary.min_latency = std::min(summary.min_latency, latency);
        summary.max_latency = std::max(summary.max_latency, latency);
        if (latency >= static_cast<unsigned int>(cfg.miss_latency_threshold)) {
            ++summary.long_latency_count;
        }
    }

    summary.avg_latency = static_cast<double>(total_latency) / cfg.iterations;
    summary.long_latency_ratio =
        static_cast<double>(summary.long_latency_count) / cfg.iterations;
    summary.latencies = std::move(h_latency);
    if (capture_indices) {
        summary.indices = std::move(h_index);
    }

    return summary;
}

ScanRow summarize_run(const RunSummary& run) {
    ScanRow row;
    row.n_bytes = run.n_bytes;
    row.n_elements = run.n_elements;
    row.long_latency_count = run.long_latency_count;
    row.long_latency_ratio = run.long_latency_ratio;
    row.avg_latency = run.avg_latency;
    row.min_latency = run.min_latency;
    row.max_latency = run.max_latency;
    return row;
}

void write_capacity_scan_csv(const std::string& path, const std::vector<ScanRow>& rows) {
    std::ofstream out(path);
    out << "N,n,long_cnt,long_ratio,avg_lat,min_lat,max_lat\n";
    for (const ScanRow& row : rows) {
        out << row.n_bytes << ","
            << row.n_elements << ","
            << row.long_latency_count << ","
            << row.long_latency_ratio << ","
            << row.avg_latency << ","
            << row.min_latency << ","
            << row.max_latency << "\n";
    }
}

void write_trace_csv(const std::string& path,
                     const RunSummary& run,
                     int miss_latency_threshold) {
    std::ofstream out(path);
    out << "id,idx,lat,long\n";
    for (int i = 0; i < static_cast<int>(run.latencies.size()); ++i) {
        out << i << ","
            << run.indices[i] << ","
            << run.latencies[i] << ","
            << (run.latencies[i] >= static_cast<unsigned int>(miss_latency_threshold) ? 1 : 0)
            << "\n";
    }
}

void write_index_csv(const std::string& path, const RunSummary& run) {
    std::ofstream out(path);
    out << "id,idx\n";
    for (int i = 0; i < static_cast<int>(run.indices.size()); ++i) {
        out << i << "," << run.indices[i] << "\n";
    }
}

void write_tvalue_csv(const std::string& path,
                      const RunSummary& run,
                      int miss_latency_threshold) {
    std::ofstream out(path);
    out << "id,lat,long\n";
    for (int i = 0; i < static_cast<int>(run.latencies.size()); ++i) {
        out << i << ","
            << run.latencies[i] << ","
            << (run.latencies[i] >= static_cast<unsigned int>(miss_latency_threshold) ? 1 : 0)
            << "\n";
    }
}

void write_cacheline_scan_csv(const std::string& path,
                              int overflow_n_bytes,
                              const std::vector<ScanRow>& rows,
                              int base_long_latency_count) {
    std::ofstream out(path);
    out << "N,dN,long_cnt,long_ratio,avg_lat,min_lat,max_lat,long_inc\n";
    for (const ScanRow& row : rows) {
        out << row.n_bytes << ","
            << (row.n_bytes - overflow_n_bytes) << ","
            << row.long_latency_count << ","
            << row.long_latency_ratio << ","
            << row.avg_latency << ","
            << row.min_latency << ","
            << row.max_latency << ","
            << (row.long_latency_count > base_long_latency_count ? 1 : 0)
            << "\n";
    }
}

int main(int argc, char** argv) {
    Config cfg;

    if (argc > 1) cfg.assumed_cache_bytes = std::atoi(argv[1]);
    if (argc > 2) cfg.cacheline_scan_extra_bytes = std::atoi(argv[2]);
    if (argc > 3) cfg.iterations = std::atoi(argv[3]);
    if (argc > 4) cfg.miss_latency_threshold = std::atoi(argv[4]);
    if (argc > 5) cfg.capacity_scan_forward_bytes = std::atoi(argv[5]);
    if (argc > 6) cfg.capacity_scan_back_bytes = std::atoi(argv[6]);
    if (argc > 7) cfg.warmup_rounds = std::atoi(argv[7]);

    if (cfg.stride_bytes != static_cast<int>(sizeof(int))) {
        std::cerr << "This implementation assumes stride_bytes == sizeof(int).\n";
        return EXIT_FAILURE;
    }
    if (cfg.assumed_cache_bytes <= 0 || cfg.iterations <= 0 ||
        cfg.miss_latency_threshold <= 0 || cfg.warmup_rounds <= 0) {
        std::cerr << "Invalid configuration.\n";
        return EXIT_FAILURE;
    }
    if (cfg.capacity_scan_forward_bytes < 0 || cfg.capacity_scan_back_bytes < 0 ||
        cfg.cacheline_scan_extra_bytes < 0) {
        std::cerr << "Invalid scan range configuration.\n";
        return EXIT_FAILURE;
    }

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "Fine-grained P-chasing configuration\n";
    std::cout << "  assumed_cache_bytes      = " << cfg.assumed_cache_bytes << "\n";
    std::cout << "  stride_bytes             = " << cfg.stride_bytes << "\n";
    std::cout << "  iterations               = " << cfg.iterations << "\n";
    std::cout << "  warmup_rounds            = " << cfg.warmup_rounds << "\n";
    std::cout << "  miss_latency_threshold   = " << cfg.miss_latency_threshold << "\n";
    std::cout << "  capacity_scan_back_bytes = " << cfg.capacity_scan_back_bytes << "\n";
    std::cout << "  capacity_scan_fwd_bytes  = " << cfg.capacity_scan_forward_bytes << "\n";
    std::cout << "  cacheline_scan_extra     = " << cfg.cacheline_scan_extra_bytes << "\n";
    std::cout << "\n";

    const int capacity_scan_start =
        align_to_stride(cfg.assumed_cache_bytes - cfg.capacity_scan_back_bytes, cfg.stride_bytes);
    const int capacity_scan_end =
        align_to_stride(cfg.assumed_cache_bytes + cfg.capacity_scan_forward_bytes, cfg.stride_bytes);

    std::vector<ScanRow> capacity_rows;
    int overflow_n_bytes = -1;
    RunSummary overflow_trace;

    std::cout << "[Stage 1] Scan capacity boundary\n";
    for (int n_bytes = capacity_scan_start; n_bytes <= capacity_scan_end; n_bytes += cfg.stride_bytes) {
        const bool capture_trace = (overflow_n_bytes < 0);
        RunSummary run = run_pointer_chase(cfg, n_bytes, capture_trace);
        ScanRow row = summarize_run(run);
        capacity_rows.push_back(row);

        std::cout << "  N = " << std::setw(6) << n_bytes
                  << " B, long_latency_count = " << std::setw(6) << row.long_latency_count
                  << ", avg_latency = " << std::setw(8) << row.avg_latency
                  << ", max_latency = " << row.max_latency << "\n";

        if (overflow_n_bytes < 0 && row.long_latency_count > 0) {
            overflow_n_bytes = n_bytes;
            overflow_trace = std::move(run);
        }
    }

    write_capacity_scan_csv("cap.csv", capacity_rows);

    if (overflow_n_bytes < 0) {
        std::cout << "\nNo long latency was observed in the current capacity scan window.\n";
        std::cout << "Please increase capacity_scan_forward_bytes or lower miss_latency_threshold.\n";
        return EXIT_SUCCESS;
    }

    write_trace_csv("trace.csv", overflow_trace, cfg.miss_latency_threshold);
    write_index_csv("idx.csv", overflow_trace);
    write_tvalue_csv("lat.csv", overflow_trace, cfg.miss_latency_threshold);

    std::cout << "\nFirst overflow point: N = " << overflow_n_bytes
              << " B, long_latency_count = " << overflow_trace.long_latency_count << "\n";
    std::cout << "Logs were written to trace.csv, idx.csv, lat.csv\n";

    std::vector<ScanRow> cacheline_rows;
    int inferred_cacheline_bytes = -1;
    const int base_long_latency_count = overflow_trace.long_latency_count;

    std::cout << "\n[Stage 2] Scan from first overflow point to infer cacheline size\n";
    for (int extra_bytes = 0; extra_bytes <= cfg.cacheline_scan_extra_bytes; extra_bytes += cfg.stride_bytes) {
        const int n_bytes = overflow_n_bytes + extra_bytes;
        RunSummary run = run_pointer_chase(cfg, n_bytes, false);
        ScanRow row = summarize_run(run);
        cacheline_rows.push_back(row);

        std::cout << "  N = " << std::setw(6) << n_bytes
                  << " B (extra " << std::setw(4) << extra_bytes
                  << " B), long_latency_count = " << std::setw(6) << row.long_latency_count
                  << ", avg_latency = " << std::setw(8) << row.avg_latency << "\n";

        if (extra_bytes > 0 && inferred_cacheline_bytes < 0 &&
            row.long_latency_count > base_long_latency_count) {
            inferred_cacheline_bytes = extra_bytes;
        }
    }

    write_cacheline_scan_csv("line.csv",
                             overflow_n_bytes,
                             cacheline_rows,
                             base_long_latency_count);

    std::cout << "\nSummary\n";
    std::cout << "  cap.csv  : capacity scan summary\n";
    std::cout << "  trace.csv: paired idx/lat log at first overflow point\n";
    std::cout << "  idx.csv  : index log at first overflow point\n";
    std::cout << "  lat.csv  : latency log at first overflow point\n";
    std::cout << "  line.csv : post-overflow long-latency summary\n";

    if (inferred_cacheline_bytes > 0) {
        std::cout << "  inferred_cacheline_bytes = " << inferred_cacheline_bytes << "\n";
    } else {
        std::cout << "  inferred_cacheline_bytes = not found in current scan range\n";
        std::cout << "  Try increasing cacheline_scan_extra_bytes.\n";
    }

    return EXIT_SUCCESS;
}
