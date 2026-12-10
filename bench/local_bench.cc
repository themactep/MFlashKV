// Local NVMe benchmark for the CUDA backend. It opens one queue per link,
// submits a fixed batch on each, and reports throughput and device counters.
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
void fail(const char* what, int rc) {
    std::fprintf(stderr, "%s: %s\n", what, std::strerror(-rc));
    std::exit(1);
}
void check(cudaError_t e) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}
double percentile(std::vector<double> v, double p) {
    if (v.empty())
        return 0;
    std::sort(v.begin(), v.end());
    const size_t i = std::min(v.size() - 1, size_t(p * (v.size() - 1)));
    return v[i];
}

struct Link {
    io::IoLink link;
    IoRequest* requests = nullptr;
    uint32_t* count = nullptr;
    IoStatus* results = nullptr;
    uint8_t* pages = nullptr;
};

void add_stats(const std::vector<Link>& links, int n, io::LinkStatistics& total) {
    total = {};
    for (int i = 0; i < n; ++i) {
        io::LinkStatistics s{};
        if (int rc = io::link_statistics(&links[i].link, &s))
            fail("link_statistics", rc);
        total.nvme_submitted += s.nvme_submitted;
        total.nvme_completed += s.nvme_completed;
        total.cq_reads += s.cq_reads;
        total.data_reads += s.data_reads;
        total.data_writes += s.data_writes;
        total.sq_doorbells += s.sq_doorbells;
        total.cq_doorbells += s.cq_doorbells;
        total.rdma_ops += s.rdma_ops;
        total.batches += s.batches;
        total.failures += s.failures;
    }
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 10 || std::strcmp(argv[1], "--local") != 0) {
        std::fprintf(stderr,
                     "Usage: %s --local GPU INDEX QID_BASE LINKS BATCH ITERATIONS MODE POLICY\n"
                     "  MODE: read|write   POLICY: fused|pipelined\n",
                     argv[0]);
        return 2;
    }
    const int gpu = std::stoi(argv[2]);
    const uint32_t index = std::stoul(argv[3]);
    const uint32_t qid_base = std::stoul(argv[4]);
    const int links_n = std::stoi(argv[5]);
    const uint32_t batch = std::stoul(argv[6]);
    const int iterations = std::stoi(argv[7]);
    const std::string mode = argv[8];
    const std::string policy_name = argv[9];
    if (links_n < 1 || links_n > 64 || batch < 1 || batch > 262144 || iterations < 1 ||
        (mode != "read" && mode != "write") ||
        (policy_name != "fused" && policy_name != "pipelined")) {
        std::fprintf(stderr, "Invalid arguments\n");
        return 2;
    }
    const Operation op = mode == "read" ? Operation::Read : Operation::Write;
    const io::ReadPolicy policy =
        policy_name == "pipelined" ? io::ReadPolicy::Pipelined : io::ReadPolicy::Fused;

    std::vector<Link> links(links_n);
    for (int i = 0; i < links_n; ++i) {
        io::LocalLinkOptions options;
        options.gpu = gpu;
        options.index = index;
        options.qid = qid_base + uint32_t(i);
        // Each queue owns a distinct block range so the measurement is not a
        // hot set shared by every link.
        options.first_block = uint64_t(i) * batch;
        options.block_count = batch;
        if (int rc = io::open_local_link(options, &links[i].link))
            fail("open_local_link", rc);
    }

    const size_t page_bytes = size_t(links_n) * batch * kBlockBytes;
    uint8_t* page_base = nullptr;
    check(cudaMalloc(&page_base, page_bytes));
    check(cudaMemset(page_base, 0x5a, page_bytes));

    std::vector<IoBatch> host_batches(links_n);
    for (int i = 0; i < links_n; ++i) {
        auto& link = links[i];
        link.pages = page_base + size_t(i) * batch * kBlockBytes;
        check(cudaMalloc(&link.requests, batch * sizeof(IoRequest)));
        check(cudaMalloc(&link.count, sizeof(uint32_t)));
        check(cudaMalloc(&link.results, batch * sizeof(IoStatus)));
        std::vector<IoRequest> requests(batch);
        for (uint32_t j = 0; j < batch; ++j)
            requests[j] = {j, link.pages + size_t(j) * kBlockBytes, 0};
        check(cudaMemcpy(link.requests, requests.data(), batch * sizeof(IoRequest), cudaMemcpyHostToDevice));
        check(cudaMemcpy(link.count, &batch, sizeof(batch), cudaMemcpyHostToDevice));
        host_batches[i] = {link.link.device, {link.requests, link.count, batch}, link.results};
    }
    IoBatch* device_batches = nullptr;
    check(cudaMalloc(&device_batches, links_n * sizeof(IoBatch)));
    check(cudaMemcpy(device_batches, host_batches.data(), links_n * sizeof(IoBatch), cudaMemcpyHostToDevice));
    cudaStream_t stream = nullptr;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    // Prefill for reads, then one warm-up submission so every mode has a result.
    if (op == Operation::Read) {
        if (int rc = io::submit_batches(device_batches, links_n, stream, Operation::Write))
            fail("submit prefill", rc);
        if (int rc = io::finish_batches(device_batches, links_n, stream, policy))
            fail("finish prefill", rc);
        check(cudaStreamSynchronize(stream));
    }
    if (int rc = io::submit_batches(device_batches, links_n, stream, op))
        fail("submit warm-up", rc);
    if (int rc = io::finish_batches(device_batches, links_n, stream, policy))
        fail("finish warm-up", rc);
    check(cudaStreamSynchronize(stream));
    IoStatus sample{};
    check(cudaMemcpy(&sample, links[0].results, sizeof(sample), cudaMemcpyDeviceToHost));
    if (sample.code != IoCode::Success) {
        std::fprintf(stderr, "warm-up I/O failed, IoCode=%u\n", unsigned(sample.code));
        return 1;
    }

    std::vector<int> scales;
    for (int l = 1; l <= links_n; l *= 2)
        scales.push_back(l);
    if (scales.back() != links_n)
        scales.push_back(links_n);

    constexpr double kMiB = 1024.0 * 1024.0;
    std::printf("local bench gpu=%d index=%u qid_base=%u batch=%u iterations=%d mode=%s policy=%s\n",
                gpu, index, qid_base, batch, iterations, mode.c_str(), policy_name.c_str());
    std::printf("%5s %10s %10s %10s %9s %9s %9s %9s %9s\n", "links", "kIOPS", "MiB/s", "batch_us",
                "io_us_min", "io_us_avg", "io_us_p50", "io_us_p99", "io_us_max");
    std::printf("# batch_us is one batch round-trip; io_us_* = batch_us/(links*batch) = 1/IOPS\n");

    io::LinkStatistics total_stats{};
    for (int l : scales) {
        for (int i = 0; i < 3; ++i) {
            if (int rc = io::submit_batches(device_batches, l, stream, op))
                fail("submit warm-up", rc);
            if (int rc = io::finish_batches(device_batches, l, stream, policy))
                fail("finish warm-up", rc);
            check(cudaStreamSynchronize(stream));
        }
        io::LinkStatistics before{};
        add_stats(links, l, before);
        std::vector<double> seconds;
        seconds.reserve(iterations);
        using clock = std::chrono::steady_clock;
        for (int it = 0; it < iterations; ++it) {
            const auto t0 = clock::now();
            if (int rc = io::submit_batches(device_batches, l, stream, op))
                fail("submit", rc);
            if (int rc = io::finish_batches(device_batches, l, stream, policy))
                fail("finish", rc);
            check(cudaStreamSynchronize(stream));
            seconds.push_back(std::chrono::duration<double>(clock::now() - t0).count());
        }
        io::LinkStatistics after{};
        add_stats(links, l, after);
        total_stats.nvme_submitted += after.nvme_submitted - before.nvme_submitted;
        total_stats.nvme_completed += after.nvme_completed - before.nvme_completed;
        total_stats.cq_reads += after.cq_reads - before.cq_reads;
        total_stats.data_reads += after.data_reads - before.data_reads;
        total_stats.data_writes += after.data_writes - before.data_writes;
        total_stats.sq_doorbells += after.sq_doorbells - before.sq_doorbells;
        total_stats.cq_doorbells += after.cq_doorbells - before.cq_doorbells;
        total_stats.rdma_ops += after.rdma_ops - before.rdma_ops;
        total_stats.batches += after.batches - before.batches;
        total_stats.failures += after.failures - before.failures;

        double total = 0;
        for (double s : seconds)
            total += s;
        const double ops = double(l) * batch * iterations;
        const std::vector<double> per_io = [&] {
            std::vector<double> v;
            v.reserve(seconds.size());
            for (double s : seconds)
                v.push_back(s * 1e6 / (double(l) * batch));
            return v;
        }();
        double avg = 0;
        for (double v : per_io)
            avg += v;
        avg /= per_io.size();
        std::printf("%5d %10.1f %10.1f %10.1f %9.2f %9.2f %9.2f %9.2f %9.2f\n", l, ops / total / 1e3,
                    ops * kBlockBytes / kMiB / total, total / iterations * 1e6, percentile(per_io, 0.0),
                    avg, percentile(per_io, 0.50), percentile(per_io, 0.99), percentile(per_io, 1.0));
    }

    std::printf("stats(nvme_submitted=%llu nvme_completed=%llu data_reads=%llu data_writes=%llu "
                "batches=%llu sq_doorbells=%llu cq_doorbells=%llu cq_snapshots=%llu failures=%llu)\n",
                (unsigned long long)total_stats.nvme_submitted,
                (unsigned long long)total_stats.nvme_completed,
                (unsigned long long)total_stats.data_reads, (unsigned long long)total_stats.data_writes,
                (unsigned long long)total_stats.batches,
                (unsigned long long)total_stats.sq_doorbells,
                (unsigned long long)total_stats.cq_doorbells, (unsigned long long)total_stats.cq_reads,
                (unsigned long long)total_stats.failures);

    for (auto& link : links) {
        if (int rc = io::close_link(&link.link))
            fail("close_link", rc);
        check(cudaFree(link.requests));
        check(cudaFree(link.count));
        check(cudaFree(link.results));
    }
    check(cudaFree(device_batches));
    check(cudaFree(page_base));
    check(cudaStreamDestroy(stream));
    return 0;
}
