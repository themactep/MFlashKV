#include "host_internal.hpp"
#include "mflashkv/local_uapi.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#define MFKV_TRACE(...)                                                                              \
    do {                                                                                             \
        if (getenv("MFKV_TRACE")) {                                                                  \
            std::fprintf(stderr, "mfkv: " __VA_ARGS__);                                               \
            std::fputc('\n', stderr);                                                                \
        }                                                                                            \
    } while (0)

namespace mflashkv::cuda::detail {
// Both transports use the same namespace geometry and SSD-visible slot addresses.
int import_geometry(LinkRemoteDevice& remote, const mflashkv_endpoint& e, uint32_t ssd_id, uint64_t first,
                    uint64_t count) {
    if (e.abi != MFLASHKV_ABI || !e.qid || e.qid > MFLASHKV_QPS || !e.nsid || !valid_queue_depth(e.depth) ||
        e.buffer_slots != e.depth || e.buffer_kind > MFLASHKV_BUFFER_HBM ||
        (e.lba_bytes != 512 && e.lba_bytes != 1024 && e.lba_bytes != 2048 && e.lba_bytes != 4096))
        return -EINVAL;
    const uint64_t total = e.ns_blocks / (kBlockBytes / e.lba_bytes);
    if (first >= total || count > total - first)
        return -EINVAL;
    remote.nvme = {ssd_id, e.nsid, e.qid, e.lba_bytes, e.ns_blocks, e.depth,
                   e.buffer_slots, first, count ? count : total - first};
    remote.memory.buffer_kind = e.buffer_kind;
    return 0;
}

int import_slots(LinkRemoteDevice& remote, const mflashkv_endpoint& e) {
    for (uint32_t i = 0; i < remote.nvme.depth; ++i) {
        if (!e.data_dma[i] || (e.data_dma[i] & (kBlockBytes - 1)))
            return -EINVAL;
        remote.memory.data_dma[i] = e.data_dma[i];
    }
    return 0;
}

// The runtime and driver APIs use the same codes for terminal device errors.
bool cuda_process_exit_required(int error) {
    switch (error) {
    case cudaErrorIllegalAddress:
    case cudaErrorAssert:
    case cudaErrorLaunchFailure:
    case cudaErrorLaunchTimeout:
    case cudaErrorHardwareStackError:
    case cudaErrorIllegalInstruction:
    case cudaErrorMisalignedAddress:
    case cudaErrorInvalidAddressSpace:
    case cudaErrorInvalidPc:
    case cudaErrorECCUncorrectable:
    case cudaErrorContextIsDestroyed:
        return true;
    default:
        return false;
    }
}

static int cuda_error(cudaError_t e) {
    if (e == cudaSuccess)
        return 0;
    if (e == cudaErrorMemoryAllocation)
        return -ENOMEM;
    if (e == cudaErrorNotSupported)
        return -ENOTSUP;
    if (e == cudaErrorInvalidDevice) {
        (void)cudaGetLastError();
        return -ENODEV;
    }
    return cuda_process_exit_required(e) ? kProcessExitRequired : -EIO;
}
static int cuda_error(CUresult e) {
    if (e == CUDA_SUCCESS)
        return 0;
    return cuda_process_exit_required(e) ? kProcessExitRequired : -EIO;
}
static void checked(cudaError_t e) {
    if (int rc = cuda_error(e))
        throw rc;
}
static uint8_t* map_local(LinkResources& r, off_t offset, uint32_t bytes, unsigned int flags = 0,
                          bool register_device = true) {
    MFKV_TRACE("mmap target offset=%lld bytes=%u", (long long)offset, bytes);
    void* host = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, r.target_fd, offset);
    if (host == MAP_FAILED) {
        MFKV_TRACE("mmap failed errno=%d", errno);
        throw -errno;
    }
    r.mappings.push_back({host, bytes, false});
    if (!register_device) {
        // CPU-only view (pre-sm_90 doorbell page). No GPU pointer is produced.
        MFKV_TRACE("mapped cpu-only offset=%lld host=%p", (long long)offset, host);
        return static_cast<uint8_t*>(host);
    }
    cudaError_t e = cudaHostRegister(host, bytes, cudaHostRegisterMapped | flags);
    if (e != cudaSuccess) {
        MFKV_TRACE("cudaHostRegister(%u, flags=%u) failed: %s", bytes,
                   cudaHostRegisterMapped | flags, cudaGetErrorString(e));
        checked(e);
    }
    r.mappings.back().registered = true;
    void* device = nullptr;
    e = cudaHostGetDevicePointer(&device, host, 0);
    if (e != cudaSuccess) {
        MFKV_TRACE("cudaHostGetDevicePointer failed: %s", cudaGetErrorString(e));
        checked(e);
    }
    MFKV_TRACE("mapped offset=%lld host=%p device=%p", (long long)offset, host, device);
    return static_cast<uint8_t*>(device);
}

static void map_staging(LinkResources& r, RemoteMemory& memory, const mflashkv_local_claim& claim) {
    const auto& e = claim.target.endpoint;
    auto* db = map_local(r, MFLASHKV_LOCAL_DB_OFFSET, e.sqdb.bytes, cudaHostRegisterIoMemory,
                         r.needs_db_device);
    r.db_host = r.mappings.back().host;
    r.sq_db_offset = e.sqdb.addr;
    r.cq_db_offset = e.cqdb.addr;
    memory.sqdb = {reinterpret_cast<uintptr_t>(db + e.sqdb.addr), 0, sizeof(uint32_t)};
    memory.cqdb = {reinterpret_cast<uintptr_t>(db + e.cqdb.addr), 0, sizeof(uint32_t)};
    const uint32_t sq_bytes = e.depth * sizeof(nvme::Command);
    const uint32_t cq_bytes = e.depth * sizeof(nvme::Completion);
    const uint32_t pool_bytes = e.depth * kBlockBytes;
    size_t cq_offset = sq_bytes;
    uint8_t *queues, *pool;
    if (e.buffer_kind == MFLASHKV_BUFFER_HBM) {
        CUipcMemHandle handle;
        static_assert(sizeof(handle) == sizeof(claim.ipc.ipc_handle));
        memcpy(&handle, claim.ipc.ipc_handle, sizeof(handle));
        CUdeviceptr ptr;
        if (int rc = cuda_error(cuIpcOpenMemHandle(&ptr, handle, CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS)))
            throw rc;
        queues = reinterpret_cast<uint8_t*>(ptr);
        cq_offset = MFLASHKV_SQ_BYTES;
        pool = queues + MFLASHKV_QUEUE_BYTES;
    } else {
        queues = map_local(r, MFLASHKV_LOCAL_QUEUE_OFFSET, sq_bytes + cq_bytes);
        pool = map_local(r, MFLASHKV_LOCAL_DATA_OFFSET, pool_bytes);
    }
    memory.sq = {reinterpret_cast<uintptr_t>(queues), 0, sq_bytes};
    memory.cq = {reinterpret_cast<uintptr_t>(queues + cq_offset), 0, cq_bytes};
    memory.data = {reinterpret_cast<uintptr_t>(pool), 0, pool_bytes};
}

// Pre-sm_90 doorbell relay. The GPU publishes the latest value and bumps the
// sequence with a system fence between them; this thread writes the BAR.
static void ring_mailbox(LinkResources* r) {
    auto* mb = static_cast<LocalMailbox*>(r->mailbox_host);
    auto* db = static_cast<uint8_t*>(r->db_host);
    uint32_t last_sq = 0, last_cq = 0;
    while (!r->ring_stop.load(std::memory_order_relaxed)) {
        const uint32_t sq = __atomic_load_n(&mb->sq_seq, __ATOMIC_ACQUIRE);
        if (sq != last_sq) {
            const uint32_t value = __atomic_load_n(&mb->sq_value, __ATOMIC_RELAXED);
            *reinterpret_cast<volatile uint32_t*>(db + r->sq_db_offset) = value;
            last_sq = sq;
        }
        const uint32_t cq = __atomic_load_n(&mb->cq_seq, __ATOMIC_ACQUIRE);
        if (cq != last_cq) {
            const uint32_t value = __atomic_load_n(&mb->cq_value, __ATOMIC_RELAXED);
            *reinterpret_cast<volatile uint32_t*>(db + r->cq_db_offset) = value;
            last_cq = cq;
        }
#if defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_pause();
#else
        std::this_thread::yield();
#endif
    }
}
} // namespace mflashkv::cuda::detail

namespace mflashkv::cuda {
int open_local_link(const LocalLinkOptions& o, IoLink* link) {
    if (!link || link->transport != LinkTransport::None || !o.target_device || !o.timeout_ns ||
        o.timeout_ns > INT64_MAX)
        return -EINVAL;
    cudaDeviceProp gpu{};
    if (int rc = detail::cuda_error(cudaSetDevice(o.gpu)))
        return rc;
    if (int rc = detail::cuda_error(cudaGetDeviceProperties(&gpu, o.gpu)))
        return rc;
    MFKV_TRACE("gpu=%d major=%d", o.gpu, gpu.major);
    if (gpu.major < 7)
        return -ENOTSUP;
    if (int rc = detail::cuda_error(detail::configure_finish_kernels())) {
        MFKV_TRACE("configure_finish_kernels rc=%d", rc);
        return rc;
    }
    try {
        auto owner = std::make_unique<detail::LinkResources>();
        auto* r = owner.get();
        // Reserve the doorbell, queue and data mappings before claiming the QID.
        r->mappings.reserve(3);
        r->gpu = o.gpu;
        r->needs_db_device = gpu.major >= 9;
        r->target_fd = open(o.target_device, O_RDWR | O_CLOEXEC);
        if (r->target_fd < 0) {
            MFKV_TRACE("open target errno=%d", errno);
            return -errno;
        }
        link->transport = LinkTransport::Local;
        link->resources = owner.release();
        r->lifecycle = LinkLifecycle::Prepared;
        mflashkv_local_claim claim{};
        claim.target.index = o.index;
        claim.target.qid = o.qid;
        if (ioctl(r->target_fd, MFLASHKV_LOCAL_QUERY, &claim)) {
            MFKV_TRACE("local query errno=%d", errno);
            throw -errno;
        }
        MFKV_TRACE("query depth=%u qid=%u db_stride=%u sqdb=%llu/%u data_dma0=%llu",
                   claim.target.endpoint.depth, claim.target.endpoint.qid, claim.target.endpoint.db_stride,
                   (unsigned long long)claim.target.endpoint.sqdb.addr, claim.target.endpoint.sqdb.bytes,
                   (unsigned long long)claim.target.endpoint.data_dma[0]);
        DeviceLink initial{};
        initial.transport = LinkTransport::Local;
        initial.timeout_ns = o.timeout_ns;
        if (int rc = detail::import_geometry(initial.remote, claim.target.endpoint, o.index, o.first_block,
                                              o.block_count))
            throw rc;
        if (initial.remote.memory.buffer_kind == MFLASHKV_BUFFER_HBM) {
            if (memcmp(gpu.uuid.bytes, claim.ipc.gpu_uuid, sizeof(gpu.uuid.bytes)))
                throw -EXDEV;
            if (gpu.gpuDirectRDMAWritesOrdering < cudaGPUDirectRDMAWritesOrderingOwner)
                throw -ENOTSUP;
        }
        // A claim consumes the QID. Only the successful claim owns the current slot addresses.
        if (ioctl(r->target_fd, MFLASHKV_LOCAL_CLAIM, &claim)) {
            MFKV_TRACE("local claim errno=%d", errno);
            throw -errno;
        }
        MFKV_TRACE("claimed");
        if (int rc = detail::import_slots(initial.remote, claim.target.endpoint))
            throw rc;
        // Keep the imported addresses on the host even if descriptor setup fails.
        link->remote = {{}, initial.remote.nvme, initial.remote.memory};
        detail::map_staging(*r, link->remote.memory, claim);
        MFKV_TRACE("staging mapped");
        initial.remote.memory = link->remote.memory;
        cudaError_t mb_err = cudaHostAlloc(&r->mailbox_host, kBlockBytes, cudaHostAllocMapped);
        if (mb_err != cudaSuccess) MFKV_TRACE("cudaHostAlloc failed: %s", cudaGetErrorString(mb_err));
        detail::checked(mb_err);
        memset(r->mailbox_host, 0, kBlockBytes);
        mb_err = cudaHostGetDevicePointer(&r->mailbox_device, r->mailbox_host, 0);
        if (mb_err != cudaSuccess) MFKV_TRACE("mailbox GetDevicePointer failed: %s", cudaGetErrorString(mb_err));
        detail::checked(mb_err);
        MFKV_TRACE("mailbox host=%p device=%p", r->mailbox_host, r->mailbox_device);
        initial.ring.mailbox = reinterpret_cast<uintptr_t>(r->mailbox_device);
        detail::checked(cudaMalloc(&r->device, sizeof(initial)));
        detail::checked(cudaMemcpy(r->device, &initial, sizeof(initial), cudaMemcpyHostToDevice));
        detail::checked(cudaStreamSynchronize(nullptr));
        MFKV_TRACE("device link copied");
        link->device = r->device;
        r->ring_stop.store(false, std::memory_order_relaxed);
        if (!r->needs_db_device) {
            try {
                r->ring = std::thread(detail::ring_mailbox, r);
            } catch (...) {
                throw -EIO;
            }
        }
        r->lifecycle = LinkLifecycle::Ready;
        MFKV_TRACE("ready");
        return 0;
    } catch (const std::bad_alloc&) {
        return -ENOMEM;
    } catch (int rc) {
        if (rc == kProcessExitRequired)
            return rc;
        const int cleanup = close_link(link);
        return cleanup ? cleanup : rc;
    }
}

int query_link_state(const IoLink* link, LinkLifecycle* out) {
    if (!link || !out)
        return -EINVAL;
#ifndef MFLASHKV_CUDA_LOCAL_ONLY
    if (link->transport == LinkTransport::RoCE)
        return detail::query_roce_link(link, out);
#endif
    *out = link->transport == LinkTransport::Local ? link->resources->lifecycle : LinkLifecycle::Empty;
    return 0;
}

int link_statistics(const IoLink* link, LinkStatistics* out) {
    if (!link || !out || !link->device || link->transport == LinkTransport::None)
        return -EINVAL;
    int gpu;
    if (link->transport == LinkTransport::Local)
        gpu = link->resources ? link->resources->gpu : 0;
#ifndef MFLASHKV_CUDA_LOCAL_ONLY
    else if (link->transport == LinkTransport::RoCE)
        gpu = link->context ? link->context->options.gpu : 0;
#endif
    else
        return -EINVAL;
    if (int rc = detail::cuda_error(cudaSetDevice(gpu)))
        return rc;
    return detail::cuda_error(
        cudaMemcpy(out, &link->device->statistics, sizeof(*out), cudaMemcpyDeviceToHost));
}

int close_link(IoLink* link) {
    if (!link)
        return -EINVAL;
#ifndef MFLASHKV_CUDA_LOCAL_ONLY
    if (link->transport == LinkTransport::RoCE)
        return detail::close_roce_link(link);
#endif
    if (link->transport == LinkTransport::None)
        return 0;
    auto* r = link->resources;
    r->lifecycle = LinkLifecycle::Closing;
    if (int rc = detail::cuda_error(cudaSetDevice(r->gpu)))
        return rc;
    if (r->device) {
        if (int rc = detail::cuda_error(cudaDeviceSynchronize()))
            return rc;
    }
    if (r->ring.joinable()) {
        r->ring_stop.store(true, std::memory_order_relaxed);
        r->ring.join();
    }
    if (r->device) {
        if (int rc = detail::cuda_error(cudaFree(r->device)))
            return rc;
        r->device = nullptr;
        link->device = nullptr;
    }
    if (r->mailbox_host) {
        if (int rc = detail::cuda_error(cudaFreeHost(r->mailbox_host)))
            return rc;
        r->mailbox_host = nullptr;
        r->mailbox_device = nullptr;
    }
    while (!r->mappings.empty()) {
        auto& m = r->mappings.back();
        if (m.registered) {
            if (int rc = detail::cuda_error(cudaHostUnregister(m.host)))
                return rc;
            m.registered = false;
        }
        if (munmap(m.host, m.bytes))
            return -errno;
        r->mappings.pop_back();
    }
    const auto& memory = link->remote.memory;
    if (memory.buffer_kind == MFLASHKV_BUFFER_HBM && memory.sq.addr) {
        if (int rc = detail::cuda_error(cuIpcCloseMemHandle(memory.sq.addr)))
            return rc;
    }
    const int rc = close(r->target_fd) ? -errno : 0;
    delete r;
    link->resources = nullptr;
    link->remote = {};
    link->transport = LinkTransport::None;
    return rc;
}
} // namespace mflashkv::cuda
