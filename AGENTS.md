# AGENTS.md — notes for future agents working in this fork

This repository is `themactep/MFlashKV`, a fork of `MiniMax-AI/MFlashKV`.

## Branches in this fork

| Branch | Base | Purpose |
|---|---|---|
| `main` | old upstream | fork main (unchanged) |
| `v100-local` | `bb41d63` + fork tooling | local NVMe backend for sm_70 (Tesla V100); DKMS/install/test/bench tooling |
| `ampere-local` | `upstream/main` (`dd5f953`) | local NVMe backend for Ampere (sm_80/sm_86) on drivers/kernels where `cudaHostRegisterIoMemory` fails |

## The one thing to know first

On some recent driver/kernel combinations (tested: Ubuntu 26.04, kernel
7.0.0-56-generic, NVIDIA 580.196.07 / 580.196.11, CUDA 12.9),
`cudaHostRegister(..., cudaHostRegisterMapped | cudaHostRegisterIoMemory)`
returns `cudaErrorInvalidValue` for **any** address (NVMe BAR, GPU BAR1, anon
memory). The GPU therefore cannot write the NVMe doorbell through the BAR on
pre-sm_90 cards, and upstream `open_local_link()` fails with `-EIO`.

`ampere-local` fixes this by porting the **CPU doorbell relay** from
`v100-local` onto current `upstream/main`:

- doorbell page is mapped CPU-only (`needs_db_device = gpu.major >= 9`),
- a pinned `cudaHostAllocMapped` mailbox is shared with the GPU,
- `nvme_doorbell()` on `__CUDA_ARCH__ < 900` publishes `{value, seq}` to the
  mailbox; a pinned host thread writes the SQ/CQ doorbells to the BAR,
- sm_90+ keeps using direct GPU MMIO stores; no behaviour change there.

Do **not** revert the relay back to `cudaHostRegisterIoMemory` for pre-sm_90.
If you see `open_local_link: Input/output error`, check whether the GPU is
sm_86 and the mailbox relay is active.

## Build (Ampere / sm_86)

```sh
make -j cuda-local ARCH=sm_86 DEPTH=256 CC=gcc-14 CXX=g++-14
make -j target TRANSPORT=local
```

Notes:
- CUDA 12.9's `nvcc` rejects gcc 15 (default on Ubuntu 26.04). Use
  `CC=gcc-14 CXX=g++-14`.
- `DEPTH` must be 256/512/1024/2048 and must match the target's
  `queue_depth`.
- The installed target module is unchanged by this branch; only the CUDA
  initiator (`local_host.cc` / `local.cuh`) needs rebuilding.

## Test workflow (exclusive target)

```sh
# 1. unbind the spare NVMe from the nvme driver (must be unmounted, no swap)
echo 0000:02:00.0 > /sys/bus/pci/drivers/nvme/unbind
# 2. load target
sudo insmod target/mflashkv_target.ko bdfs=0000:02:00.0 serials=<SERIAL> \
     queue_count=1 queue_depth=256
# 3. write then restart target, then read back
sudo build/cuda-local/sm_86/d256/write --local 0 0 1 0 in.bin
sudo target/target_ctl stop 0 && sudo rmmod mflashkv_target
sudo insmod target/mflashkv_target.ko bdfs=... serials=... queue_count=1 queue_depth=256
sudo build/cuda-local/sm_86/d256/read  --local 0 0 1 0 out.bin
cmp in.bin out.bin

# 4. restore
sudo target/target_ctl stop 0 && sudo rmmod mflashkv_target
echo 0000:02:00.0 > /sys/bus/pci/drivers/nvme/bind
```

Helper scripts wrapping this live in `scripts/ampere-local/` (copy
`local-ssd.env.example` to `local-ssd.env` and edit BDF/serial/GPU first).

### Gotchas

- **A QID is single-claim per target initialization.** Once an application
  closes its link, the QID becomes `LOCAL_RETIRED`; restart the target
  (stop + reload) before the next session.
- **CUDA device index != `nvidia-smi` order.** The `--local GPU` argument is
  the CUDA index. On the reference machine the RTX 3060 is CUDA 0 while
  `nvidia-smi` lists the A2000 first. Do not assume they match.
- `getconf PAGESIZE` must be 4096.
- The target owns the controller exclusively; the SSD must be offline,
  unmounted, and not used as swap.
- The target module resets/identifies controller namespace 1; the branch does
  not change target code.
- `DeviceLink` grew a `LocalRing ring` field: recompile applications against
  the new headers/library (the module ABI is unchanged).
- sm_70/V100 needs the `v100-local` branch (it relaxes the `gpu.major < 8`
  gate and provides the sm_70 read path); this branch targets sm_80/sm_86.

See `docs/AMPERE_LOCAL.md` for the full technical write-up.
