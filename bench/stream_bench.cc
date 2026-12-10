// Layer-sized streaming benchmark: read a large synthetic weight region from
// the local SSD in chunks, or copy the same chunks from pinned host DRAM. It
// writes the region once with FUA before the read passes.
#include "mflashkv/cuda.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace mflashkv;
namespace io = mflashkv::cuda;

namespace {
using clock_type = std::chrono::steady_clock;

[[noreturn]] void fail(const char* what, int rc) {
    std::fprintf(stderr, "%s: %s\n", what, std::strerror(-rc));
    std::exit(1);
}
void check(cudaError_t e) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}
double mean(const std::vector<double>& v) {
    double s = 0;
    for (double x : v)
        s += x;
    return v.empty() ? 0 : s / double(v.size());
}
double percentile(std::vector<double> v, double p) {
    if (v.empty())
        return 0;
    std::sort(v.begin(), v.end());
    const size_t i = std::min(v.size() - 1, size_t(p * (v.size() - 1)));
    return v[i];
}
void report(const char* mode, int chunk_mb, int region_mb, int iters, double gib_s,
            const std::vector<double>& chunk_ms) {
    std::printf("CSV,%s,%d,%d,%d,%.4f,%.3f,%.3f,%.3f\n", mode, chunk_mb, region_mb, iters, gib_s,
                mean(chunk_ms), percentile(chunk_ms, 0.50), percentile(chunk_ms, 0.99));
    std::printf("stream %-4s chunk=%4dMB region=%dMB iters=%d  %6.3f GiB/s  chunk ms "
                "mean/p50/p99 = %.2f/%.2f/%.2f\n",
                mode, chunk_mb, region_mb, iters, gib_s, mean(chunk_ms), percentile(chunk_ms, 0.50),
                percentile(chunk_ms, 0.99));
}
void build_requests(std::vector<IoRequest>& requests, size_t region_blocks, size_t stride_blocks,
                    uint8_t* buffer) {
    requests.resize(region_blocks);
    for (size_t j = 0; j < region_blocks; ++j)
        requests[j] = {j, buffer + (j % stride_blocks) * kBlockBytes, 0};
}
std::vector<int> parse_chunks(const char* text) {
    std::vector<int> out;
    std::string s(text);
    size_t pos = 0;
    while (pos <= s.size()) {
        const size_t comma = s.find(',', pos);
        const std::string part = s.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        if (part.empty())
            fail("empty chunk size", -EINVAL);
        out.push_back(std::stoi(part));
        if (comma == std::string::npos)
            break;
        pos = comma + 1;
    }
    return out;
}

int run_ssd(int gpu, uint32_t index, uint32_t qid, uint64_t first_block, int region_mb,
            const std::vector<int>& chunks, int iters) {
    const size_t region_bytes = size_t(region_mb) << 20;
    const size_t region_blocks = region_bytes / kBlockBytes;
    const int max_mb = *std::max_element(chunks.begin(), chunks.end());
    const size_t max_bytes = size_t(max_mb) << 20;
    const size_t max_blocks = max_bytes / kBlockBytes;
    if (!region_bytes || region_bytes % max_bytes) {
        std::fprintf(stderr, "region must be a multiple of the largest chunk\n");
        return 2;
    }
    for (int mb : chunks) {
        if (mb <= 0 || (region_bytes % (size_t(mb) << 20))) {
            std::fprintf(stderr, "chunk %d MB does not divide the region\n", mb);
            return 2;
        }
    }

    check(cudaSetDevice(gpu));
    uint8_t* buffer = nullptr;
    check(cudaMalloc(&buffer, max_bytes));
    check(cudaMemset(buffer, 0x5a, max_bytes));

    io::IoLink link;
    io::LocalLinkOptions options;
    options.gpu = gpu;
    options.index = index;
    options.qid = qid;
    options.first_block = first_block;
    options.block_count = region_blocks;
    if (int rc = io::open_local_link(options, &link))
        fail("open_local_link", rc);

    IoRequest* d_requests = nullptr;
    uint32_t* d_count = nullptr;
    IoStatus* d_results = nullptr;
    IoBatch* d_batch = nullptr;
    check(cudaMalloc(&d_requests, region_blocks * sizeof(IoRequest)));
    check(cudaMalloc(&d_count, sizeof(uint32_t)));
    check(cudaMalloc(&d_results, max_blocks * sizeof(IoStatus)));
    check(cudaMalloc(&d_batch, sizeof(IoBatch)));
    cudaStream_t stream = nullptr;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    std::vector<IoRequest> requests;
    // Prefill the region once with the largest chunk (FUA writes).
    build_requests(requests, region_blocks, max_blocks, buffer);
    check(cudaMemcpy(d_requests, requests.data(), region_blocks * sizeof(IoRequest),
                     cudaMemcpyHostToDevice));
    uint32_t count = uint32_t(max_blocks);
    check(cudaMemcpy(d_count, &count, sizeof(count), cudaMemcpyHostToDevice));
    IoBatch batch{link.device, {d_requests, d_count, uint32_t(max_blocks)}, d_results};
    const auto pre0 = clock_type::now();
    for (size_t c = 0; c < region_blocks / max_blocks; ++c) {
        batch.requests.items = d_requests + c * max_blocks;
        batch.requests.capacity = uint32_t(max_blocks);
        check(cudaMemcpy(d_batch, &batch, sizeof(batch), cudaMemcpyHostToDevice));
        if (int rc = io::submit_batches(d_batch, 1, stream, Operation::Write))
            fail("submit prefill", rc);
        if (int rc = io::finish_batches(d_batch, 1, stream))
            fail("finish prefill", rc);
        check(cudaStreamSynchronize(stream));
    }
    const double prefill_s = std::chrono::duration<double>(clock_type::now() - pre0).count();
    std::printf("prefill region=%dMB %6.3f GiB/s (%.1f s)\n", region_mb,
                double(region_bytes) / double(1ULL << 30) / prefill_s, prefill_s);

    for (int mb : chunks) {
        const size_t chunk_bytes = size_t(mb) << 20;
        const size_t chunk_blocks = chunk_bytes / kBlockBytes;
        const size_t chunk_count = region_blocks / chunk_blocks;
        build_requests(requests, region_blocks, chunk_blocks, buffer);
        check(cudaMemcpy(d_requests, requests.data(), region_blocks * sizeof(IoRequest),
                         cudaMemcpyHostToDevice));
        count = uint32_t(chunk_blocks);
        check(cudaMemcpy(d_count, &count, sizeof(count), cudaMemcpyHostToDevice));
        batch.requests.capacity = uint32_t(chunk_blocks);
        std::vector<double> chunk_ms;
        chunk_ms.reserve(size_t(iters) * chunk_count);
        const auto start = clock_type::now();
        for (int it = 0; it < iters; ++it) {
            for (size_t c = 0; c < chunk_count; ++c) {
                batch.requests.items = d_requests + c * chunk_blocks;
                check(cudaMemcpy(d_batch, &batch, sizeof(batch), cudaMemcpyHostToDevice));
                const auto t0 = clock_type::now();
                if (int rc = io::submit_batches(d_batch, 1, stream, Operation::Read))
                    fail("submit read", rc);
                if (int rc = io::finish_batches(d_batch, 1, stream, io::ReadPolicy::Pipelined))
                    fail("finish read", rc);
                check(cudaStreamSynchronize(stream));
                chunk_ms.push_back(
                    std::chrono::duration<double, std::milli>(clock_type::now() - t0).count());
            }
        }
        const double total_s = std::chrono::duration<double>(clock_type::now() - start).count();
        const double gib = double(size_t(iters) * region_bytes) / double(1ULL << 30);
        report("ssd", mb, region_mb, iters, gib / total_s, chunk_ms);
    }

    if (int rc = io::close_link(&link)) fail("close_link", rc);
    check(cudaFree(d_requests));
    check(cudaFree(d_count));
    check(cudaFree(d_results));
    check(cudaFree(d_batch));
    check(cudaFree(buffer));
    check(cudaStreamDestroy(stream));
    return 0;
}

int run_host(int gpu, int region_mb, const std::vector<int>& chunks, int iters) {
    const size_t region_bytes = size_t(region_mb) << 20;
    const int max_mb = *std::max_element(chunks.begin(), chunks.end());
    const size_t max_bytes = size_t(max_mb) << 20;
    if (!region_bytes || region_bytes % max_bytes) {
        std::fprintf(stderr, "region must be a multiple of the largest chunk\n");
        return 2;
    }
    for (int mb : chunks)
        if (mb <= 0 || (region_bytes % (size_t(mb) << 20))) {
            std::fprintf(stderr, "chunk %d MB does not divide the region\n", mb);
            return 2;
        }

    check(cudaSetDevice(gpu));
    void* host = nullptr;
    check(cudaHostAlloc(&host, max_bytes, cudaHostAllocDefault));
    std::memset(host, 0x5a, max_bytes);
    uint8_t* device = nullptr;
    check(cudaMalloc(&device, max_bytes));
    check(cudaMemset(device, 0, max_bytes));
    cudaStream_t stream = nullptr;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    for (int mb : chunks) {
        const size_t chunk_bytes = size_t(mb) << 20;
        const size_t chunk_count = region_bytes / chunk_bytes;
        std::vector<double> chunk_ms;
        chunk_ms.reserve(size_t(iters) * chunk_count);
        const auto start = clock_type::now();
        for (int it = 0; it < iters; ++it) {
            for (size_t c = 0; c < chunk_count; ++c) {
                const auto t0 = clock_type::now();
                check(cudaMemcpyAsync(device, host, chunk_bytes, cudaMemcpyHostToDevice, stream));
                check(cudaStreamSynchronize(stream));
                chunk_ms.push_back(
                    std::chrono::duration<double, std::milli>(clock_type::now() - t0).count());
            }
        }
        const double total_s = std::chrono::duration<double>(clock_type::now() - start).count();
        const double gib = double(size_t(iters) * region_bytes) / double(1ULL << 30);
        report("host", mb, region_mb, iters, gib / total_s, chunk_ms);
    }

    check(cudaFreeHost(host));
    check(cudaFree(device));
    check(cudaStreamDestroy(stream));
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 10 || std::strcmp(argv[1], "--local") != 0) {
        std::fprintf(stderr,
                     "Usage: %s --local GPU INDEX QID FIRST_BLOCK REGION_MB CHUNK_MB_LIST ITERS MODE\n"
                     "  MODE: ssd|host   CHUNK_MB_LIST: e.g. 16,64,256,1024\n",
                     argv[0]);
        return 2;
    }
    const int gpu = std::stoi(argv[2]);
    const uint32_t index = std::stoul(argv[3]);
    const uint32_t qid = std::stoul(argv[4]);
    const uint64_t first_block = std::stoull(argv[5]);
    const int region_mb = std::stoi(argv[6]);
    const std::vector<int> chunks = parse_chunks(argv[7]);
    const int iters = std::stoi(argv[8]);
    const std::string mode = argv[9];
    if (iters < 1 || chunks.empty())
        return 2;
    if (mode == "ssd")
        return run_ssd(gpu, index, qid, first_block, region_mb, chunks, iters);
    if (mode == "host")
        return run_host(gpu, region_mb, chunks, iters);
    std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
    return 2;
}
