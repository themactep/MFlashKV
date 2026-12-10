// Functional test for the CUDA local backend. It claims one QID and runs
// write/read, both read policies, multi-wave batches and rejection paths.
#include "mflashkv/cuda.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace mflashkv;
namespace io = mflashkv::cuda;

namespace {
int failures = 0;

void check(bool ok, const char* what) {
    std::printf("%s: %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok)
        ++failures;
}
void cuda_check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

struct Harness {
    static constexpr uint32_t kMax = 320;
    io::IoLink link;
    uint8_t *src = nullptr, *dst = nullptr;
    IoRequest* requests = nullptr;
    uint32_t* count = nullptr;
    IoStatus* results = nullptr;
    IoBatch* batch = nullptr;
    cudaStream_t stream = nullptr;

    void open(int gpu, uint32_t index, uint32_t qid) {
        io::LocalLinkOptions options;
        options.gpu = gpu;
        options.index = index;
        options.qid = qid;
        options.first_block = 0;
        options.block_count = 0;
        if (int rc = io::open_local_link(options, &link)) {
            std::fprintf(stderr, "open_local_link: %s\n", std::strerror(-rc));
            std::exit(1);
        }
        cuda_check(cudaMalloc(&src, kMax * kBlockBytes), "cudaMalloc src");
        cuda_check(cudaMalloc(&dst, kMax * kBlockBytes), "cudaMalloc dst");
        cuda_check(cudaMalloc(&requests, kMax * sizeof(IoRequest)), "cudaMalloc requests");
        cuda_check(cudaMalloc(&count, sizeof(uint32_t)), "cudaMalloc count");
        cuda_check(cudaMalloc(&results, kMax * sizeof(IoStatus)), "cudaMalloc results");
        cuda_check(cudaMalloc(&batch, sizeof(IoBatch)), "cudaMalloc batch");
        cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    }

    static uint8_t pattern(uint32_t block) { return uint8_t(0x40 + block * 7); }

    void fill(uint32_t blocks) {
        std::vector<uint8_t> image(size_t(blocks) * kBlockBytes);
        for (uint32_t b = 0; b < blocks; ++b)
            std::memset(image.data() + size_t(b) * kBlockBytes, pattern(b), kBlockBytes);
        cuda_check(cudaMemcpy(src, image.data(), image.size(), cudaMemcpyHostToDevice), "fill");
        cuda_check(cudaMemset(dst, 0, size_t(blocks) * kBlockBytes), "clear dst");
    }

    bool verify(uint32_t blocks) {
        std::vector<uint8_t> image(size_t(blocks) * kBlockBytes);
        cuda_check(cudaMemcpy(image.data(), dst, image.size(), cudaMemcpyDeviceToHost), "read dst");
        for (uint32_t b = 0; b < blocks; ++b)
            for (size_t i = 0; i < kBlockBytes; ++i)
                if (image[size_t(b) * kBlockBytes + i] != pattern(b))
                    return false;
        return true;
    }

    std::vector<IoStatus> run(uint64_t first, uint32_t n, uint8_t* base, Operation op,
                              io::ReadPolicy policy) {
        std::vector<IoRequest> host(kMax);
        for (uint32_t j = 0; j < n; ++j)
            host[j] = {first + j, base + size_t(j) * kBlockBytes, 0};
        if (n)
            cuda_check(cudaMemcpy(requests, host.data(), n * sizeof(IoRequest), cudaMemcpyHostToDevice),
                       "requests");
        cuda_check(cudaMemcpy(count, &n, sizeof(n), cudaMemcpyHostToDevice), "count");
        const IoBatch host_batch{link.device, {requests, count, kMax}, results};
        cuda_check(cudaMemcpy(batch, &host_batch, sizeof(host_batch), cudaMemcpyHostToDevice), "batch");
        if (int rc = io::submit_batches(batch, 1, stream, op)) {
            std::fprintf(stderr, "submit_batches: %s\n", std::strerror(-rc));
            std::exit(1);
        }
        if (int rc = io::finish_batches(batch, 1, stream, policy)) {
            std::fprintf(stderr, "finish_batches: %s\n", std::strerror(-rc));
            std::exit(1);
        }
        cuda_check(cudaStreamSynchronize(stream), "stream sync");
        std::vector<IoStatus> out(n);
        if (n)
            cuda_check(cudaMemcpy(out.data(), results, n * sizeof(IoStatus), cudaMemcpyDeviceToHost),
                       "results");
        return out;
    }

    bool all_success(const std::vector<IoStatus>& out) {
        for (const auto& s : out)
            if (s.code != IoCode::Success)
                return false;
        return true;
    }

    void close() {
        if (int rc = io::close_link(&link))
            std::fprintf(stderr, "close_link: %s\n", std::strerror(-rc));
        cuda_check(cudaFree(src), "free src");
        cuda_check(cudaFree(dst), "free dst");
        cuda_check(cudaFree(requests), "free requests");
        cuda_check(cudaFree(count), "free count");
        cuda_check(cudaFree(results), "free results");
        cuda_check(cudaFree(batch), "free batch");
        cuda_check(cudaStreamDestroy(stream), "destroy stream");
    }
};
} // namespace

int main(int argc, char** argv) {
    if (argc != 5 || std::strcmp(argv[1], "--local") != 0) {
        std::fprintf(stderr, "Usage: %s --local GPU INDEX QID\n", argv[0]);
        return 2;
    }
    const int gpu = std::stoi(argv[2]);
    const uint32_t index = std::stoul(argv[3]);
    const uint32_t qid = std::stoul(argv[4]);
    Harness t;
    t.open(gpu, index, qid);

    // 1. Write 8 blocks and read them back with the fused policy.
    t.fill(8);
    auto w8 = t.run(0, 8, t.src, Operation::Write, io::ReadPolicy::Fused);
    check(t.all_success(w8), "write 8 blocks");
    auto r8f = t.run(0, 8, t.dst, Operation::Read, io::ReadPolicy::Fused);
    check(t.all_success(r8f) && t.verify(8), "read 8 blocks (fused)");

    // 2. Same data with the pipelined read policy.
    cuda_check(cudaMemset(t.dst, 0, 8 * kBlockBytes), "clear dst");
    auto r8p = t.run(0, 8, t.dst, Operation::Read, io::ReadPolicy::Pipelined);
    check(t.all_success(r8p) && t.verify(8), "read 8 blocks (pipelined)");

    // 3. A batch larger than one wave (depth - 1 = 255).
    t.fill(300);
    auto w300 = t.run(0, 300, t.src, Operation::Write, io::ReadPolicy::Fused);
    check(t.all_success(w300), "write 300 blocks (multi-wave)");
    cuda_check(cudaMemset(t.dst, 0, 300 * kBlockBytes), "clear dst");
    auto r300 = t.run(0, 300, t.dst, Operation::Read, io::ReadPolicy::Fused);
    check(t.all_success(r300) && t.verify(300), "read 300 blocks (multi-wave)");

    // 4. An out-of-range block is rejected without faulting the link.
    const uint64_t beyond = t.link.remote.nvme.block_count;
    auto bad = t.run(beyond, 1, t.dst, Operation::Read, io::ReadPolicy::Fused);
    check(bad.size() == 1 && bad[0].code == IoCode::NotCompleted, "reject out-of-range block");
    auto after_bad = t.run(0, 1, t.dst, Operation::Read, io::ReadPolicy::Fused);
    check(t.all_success(after_bad), "link remains usable after rejection");

    // 5. A zero-count batch must be a no-op.
    auto idle = t.run(0, 0, t.dst, Operation::Read, io::ReadPolicy::Fused);
    check(idle.empty(), "zero-count batch is a no-op");

    io::LinkStatistics stats{};
    if (int rc = io::link_statistics(&t.link, &stats)) {
        std::fprintf(stderr, "link_statistics: %s\n", std::strerror(-rc));
        ++failures;
    } else {
        std::printf("stats: submitted=%llu completed=%llu data_reads=%llu data_writes=%llu "
                    "batches=%llu sqdb=%llu cqdb=%llu cq_snapshots=%llu failures=%llu\n",
                    (unsigned long long)stats.nvme_submitted,
                    (unsigned long long)stats.nvme_completed,
                    (unsigned long long)stats.data_reads, (unsigned long long)stats.data_writes,
                    (unsigned long long)stats.batches, (unsigned long long)stats.sq_doorbells,
                    (unsigned long long)stats.cq_doorbells, (unsigned long long)stats.cq_reads,
                    (unsigned long long)stats.failures);
        // 8 + 8 + 8 + 300 + 300 + 1 requests submit; the invalid and zero-count
        // batches do not. Reads may be copied more than once by the fused policy.
        check(stats.failures == 0, "counter: no transport failures");
        check(stats.nvme_submitted == 625, "counter: 625 commands submitted");
        check(stats.nvme_completed == 625, "counter: 625 commands completed");
        check(stats.data_writes == 308, "counter: 308 write pages copied");
        check(stats.data_reads >= 317, "counter: read pages copied");
    }
    t.close();
    std::printf("%s\n", failures ? "RESULT: FAIL" : "RESULT: PASS");
    return failures ? 1 : 0;
}
