# Ampere (sm_80 / sm_86) local NVMe backend

Branch `ampere-local`, based on `upstream/main` (`dd5f953`).

## Problem

Upstream's CUDA local NVMe path lets the GPU drive the NVMe queue directly.
For the SQ/CQ doorbell, `src/cuda/local_host.cc` registers the controller BAR
page as CUDA-accessible MMIO:

```c
cudaHostRegister(host, bytes, cudaHostRegisterMapped | cudaHostRegisterIoMemory);
```

On recent drivers/kernels (tested: Ubuntu 26.04, kernel 7.0.0-56-generic,
NVIDIA 580.196.07, CUDA 12.9) this call returns `cudaErrorInvalidValue` for
**any** address — the NVMe BAR, the GPU's own BAR1, anonymous memory, memfd
memory. It is not an MFlashKV bug and not topological (fails on same and
different PCIe root complexes); `NVreg_IgnoreMMIOCheck=1` does not help; the
same limitation is documented on the V100 host `brain` (driver 580.196.11).

As a result `open_local_link()` fails with `-EIO` (the wrapped
`cudaErrorInvalidValue`) and no local I/O is possible.

## Fix: CPU doorbell relay

Ported from the fork's `v100-local` branch onto current `upstream/main`.
Upstream main already contains the pre-Hopper `cp.async` read path and the
`gpu.major < 8` gate for Ampere, so only the doorbell mechanism needed
porting (and the `gpu.major < 7` sm_70 relaxation / volatile read copy from
`v100-local` were not carried over; this branch targets Ampere).

### Device side (`src/cuda/local.cuh`)

`nvme_doorbell()` changed signature from `(uint64_t addr, uint32_t value)` to
`(DeviceLink* q, bool sq, uint32_t value)`:

- `__CUDA_ARCH__ >= 900`: unchanged — direct MMIO store
  `fence.acq_rel.sys; st.global.mmio.relaxed.sys.u32`.
- `__CUDA_ARCH__ < 900`: the GPU writes `sq_value`/`cq_value` to a pinned host
  mailbox, `__threadfence_system()`, then bumps `sq_seq`/`cq_seq` in
  `q->ring`. No BAR store from the GPU.

All call sites updated (`post_local`, `fence_hbm_reads` x2, `finish_local`).

### Shared memory structures (`include/mflashkv/cuda_link.hpp`)

```c
struct alignas(64) LocalMailbox {
    uint32_t sq_value, sq_seq, cq_value, cq_seq, stop;
    uint32_t reserved[11];
};
struct LocalRing {
    uint64_t mailbox = 0; // CUDA device address of the host mailbox
    uint32_t sq_seq = 0, cq_seq = 0, reserved = 0;
};
struct DeviceLink : IoLinkDevice {
    ...
    LocalRing ring{};
};
```

### Host side (`src/cuda/local_host.cc`, `src/cuda/host_internal.hpp`)

- `LinkResources` gained `needs_db_device`, `mailbox_host/device`, `db_host`,
  `sq_db_offset`, `cq_db_offset`, `std::thread ring`, `std::atomic<bool>
  ring_stop`.
- `map_local()` gained `register_device` parameter; when false it returns the
  CPU mapping only (no `cudaHostRegister`).
- `map_staging()` maps the doorbell page CPU-only when
  `needs_db_device == false` and remembers the BAR offsets.
- `open_local_link()` sets `needs_db_device = gpu.major >= 9`, allocates a
  pinned `cudaHostAllocMapped` mailbox (zeroed), stores its device pointer in
  `initial.ring.mailbox`, and starts the relay thread when
  `!needs_db_device`.
- `ring_mailbox()` busy-polls `sq_seq`/`cq_seq` with acquire loads and writes
  the SQ/CQ doorbell values to the mapped BAR (volatile store). x86 spins with
  `__builtin_ia32_pause()`, other arches `std::this_thread::yield()`.
- `close_link()` stops and joins the relay thread, then frees the mailbox
  (`cudaFreeHost`) before unmapping.

There is one pinned relay thread per local link.

## Files changed

| File | Change |
|---|---|
| `include/mflashkv/cuda_link.hpp` | `LocalMailbox`, `LocalRing`, `DeviceLink::ring` |
| `src/cuda/host_internal.hpp` | includes, mailbox/thread fields in `LinkResources` |
| `src/cuda/local.cuh` | `nvme_doorbell(DeviceLink*, bool sq, uint32_t)`; pre-sm_90 mailbox branch; call sites |
| `src/cuda/local_host.cc` | CPU-only doorbell map, `ring_mailbox` thread, mailbox alloc/free, start/stop in open/close |
| `docs/AMPERE_LOCAL.md` | this document |
| `AGENTS.md` | agent-oriented build/test guide |
| `scripts/ampere-local/*` | helper scripts for unbind/rebind, target start/stop/restart, run |

Target module (`target/`) is **unchanged** from upstream `dd5f953`.

## Build

```sh
make -j cuda-local ARCH=sm_86 DEPTH=256 CC=gcc-14 CXX=g++-14
make -j target TRANSPORT=local
```

- Use `gcc-14` / `g++-14`: CUDA 12.9's `nvcc` rejects gcc 15 (Ubuntu 26.04
  default).
- `ARCH` must be `sm_86` for RTX 3060 / A2000; `DEPTH` must match the
  target's `queue_depth` (256, 512, 1024 or 2048).
- `DeviceLink` layout changed, so recompile callers against the new headers.

## Verified

Reference machine: Ubuntu 26.04.1, kernel 7.0.0-56-generic, CUDA 12.9,
NVIDIA 580.196.07, RTX 3060 12 GB (CUDA 0) and RTX A2000 8 GB (CUDA 1), both
sm_86; Samsung PM9C1a 256 GB on PCI `0000:02:00.0`.

- `open_local_link()` succeeds, write of block 0 and block 12345, restart
  target, read back, `cmp`/sha256 match.
- Verified on both GPUs (CUDA index 0 and 1).
- `cudaHostRegister(IoMemory)` failure reproduced independently for the NVMe
  BAR and GPU BAR1 before the fix.

## Notes / limitations

- One host relay thread per local link (pinned busy-poll). Doorbell latency is
  bounded by the relay; expect lower peak I/OPS than direct GPU MMIO on Hopper.
- A QID is single-claim per target initialization: after closing a link it is
  `LOCAL_RETIRED`; restart the target before the next session.
- The CUDA device index passed to `--local` is the CUDA ordinal, which does
  not always match `nvidia-smi` ordering.
- Target module must be built/loaded with matching `queue_depth`; target owns
  the SSD exclusively (unmount, no swap).
- This branch does not address sm_70 (V100); use `v100-local` for that.
