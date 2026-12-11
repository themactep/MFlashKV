# Serving Models Larger Than VRAM with GPU-Initiated NVMe

### A feasibility study on four V100s and one consumer NVMe SSD

Technical report · December 2026

## Abstract

Models are outgrowing accelerator memory. We ask whether a GPU-initiated local
NVMe path can back a model that does not fit in VRAM. On a host with four
16 GiB V100s (64 GiB total) and a 256 GB Samsung PM9C1a on PCIe 3.0 x4, we
measure the MFlashKV local backend and an analytic out-of-core schedule.

Layer-sized reads from the SSD reach **2.51–2.55 GiB/s** and are nearly
independent of chunk size from 16 MB to 1 GiB. Pinned host-to-HBM copies reach
**5.55–5.58 GiB/s**, so the SSD is about 2.2× slower than the host tier.
Writing the region once with FUA runs at 0.33 GiB/s.

The SSD can **store** up to 222 GiB: a 70B FP16 model (130 GiB) can be streamed
in 51 s and a 175B FP8 model (163 GiB) in 64 s. It cannot make either model
resident. Streaming all weights per token would take 51 s and 64 s per token,
respectively, against roughly 5–12 ms of compute: the schedule is I/O-bound by
about 5,500–11,000×. The SSD is therefore a capacity/loading tier, not a VRAM
extension. Out-of-core execution is plausible for model loading, layer or expert
prefetch with high reuse, paged KV caches and checkpoints; dense per-token
streaming at interactive rates is not. Host DRAM (112.6 GiB, 5.58 GiB/s) should
be used first; MFlashKV's value is GPU-initiated access to the tier beyond it.

## 1. Introduction

A 70B-parameter model in FP16 needs roughly 130 GiB of weights, twice the 64 GiB
of four V100s. Practitioners respond with sharding, host offload, quantization,
or storage offload. GPU-initiated storage is attractive because the device can
fetch what it needs without a CPU round trip: the same queue is driven by a GPU
kernel that already knows the next layer or expert.

This report asks a narrower question than "can it run": **what does the storage
tier actually deliver, and which out-of-core schedules does that make viable?**
We measure MFlashKV's local NVMe path on real hardware, compare it with the host
DRAM tier, and convert the measured bandwidth into model-level numbers. We do
not claim a full transformer runtime; the model-level times are analytic from
measured bandwidth and a stated compute rate.

## 2. The local NVMe path

MFlashKV's local backend gives each link one NVMe I/O queue. The target module
owns the controller; a CUDA kernel submits 4 KiB block requests and completes
them on the same stream. On V100 (sm_70) the GPU cannot post PCIe MMIO stores,
so a host thread relays SQ/CQ doorbells through a mailbox; on Hopper the GPU
posts them directly. Payloads are staged in host DRAM (the default DRAM target)
and copied to the requesting GPU's HBM. The protocol moves 4 KiB pages; a batch
is issued in waves of up to 255 requests.

The device is a 256 GB class drive (238.5 GB, 222 GiB), one namespace, and no
filesystem: a model must be laid out in 4 KiB blocks with an application
manifest. The installed target exports eight queues by default (up to 160).

## 3. Experimental setup

- **Host:** single-socket Xeon E5-2697 v2, 12 cores / 24 threads, 121 GB DRAM.
- **GPUs:** four Tesla V100-SXM2-16GB (sm_70), 64 GiB total. Streaming test on
  GPU 3.
- **SSD:** Samsung PM9C1a 256 GB, `0000:02:00.0`, PCIe 3.0 x4 after CPU bifurcation.
- **Software:** Linux 7.0.0-48, CUDA 12.9, MFlashKV local target, one queue,
  depth 256, FUA writes, GPU 3.
- **Streaming test:** an 8 GiB synthetic weight region is written once with FUA,
  then read in 16, 64, 256 and 1024 MB chunks, three passes per chunk size. The
  same chunk sizes are copied from pinned host DRAM to HBM.
- **4 KiB queue comparison:** from the earlier QD256 benchmark
  (`tests/COMPARISON.md`); those numbers cover a different,
  queue-oriented access pattern.

## 4. Streaming measurements

| chunk | SSD GiB/s | SSD chunk ms | host GiB/s | host chunk ms |
|---:|---:|---:|---:|---:|
| 16 MB | 2.512 | 6.21 | 5.551 | 2.81 |
| 64 MB | 2.538 | 24.61 | 5.571 | 11.22 |
| 256 MB | 2.547 | 98.14 | 5.579 | 44.81 |
| 1024 MB | 2.545 | 392.82 | 5.584 | 179.09 |

![Layer-sized streaming](results/stream-tier.svg)

The prefill wrote 8 GiB at **0.330 GiB/s** (24.2 s). The SSD read rate is stable
above 16 MB; the 16 MB case is only 1.4% below 1 GiB, so layer-sized requests do
not pay a meaningful per-chunk penalty. The host tier is 2.19× faster and flat
across chunk sizes.

The streaming rate is higher than the earlier queue benchmark (1.82 GiB/s with
one queue, 1.22 with four, 1.63 for the stock `nvme` + fio path at 12 jobs). The difference
is the access pattern: the streaming test reads a contiguous 8 GiB region in
large sequential chunks, while the queue benchmark cycles a 1 GB working set at
4 KiB granularity. Model loading resembles the former.

## 5. Capacity and schedule

`docs/MULTI_GPU.md` discusses rank/QID mapping. The capacities on this host are
**64 GiB HBM**, **112.6 GiB host DRAM**, and **222 GiB SSD**.

![Model size vs. storage tier](results/model-fit.svg)

| model | size | fits | full pass SSD | full pass host | compute/token | I/O / compute |
|---|---:|---|---:|---:|---:|---:|
| 7B FP16 | 13.0 GiB | VRAM | 5.1 s | 2.3 s | 0.47 ms | ~11,000× |
| 13B FP16 | 24.2 GiB | VRAM | 9.5 s | 4.3 s | 0.87 ms | ~11,000× |
| 30B FP16 | 55.9 GiB | VRAM (tight) | 22.0 s | 10.0 s | 2.0 ms | ~11,000× |
| 70B FP8 | 65.2 GiB | host | 25.6 s | 11.7 s | 4.7 ms | ~5,500× |
| 70B FP16 | 130.4 GiB | SSD | 51.2 s | — | 4.7 ms | ~11,000× |
| 175B FP8 | 163.0 GiB | SSD | 64.0 s | — | 11.7 ms | ~5,500× |
| 175B FP16 | 326.0 GiB | no tier | — | — | 11.7 ms | — |

Sizes are GiB; full-pass times use the measured 2.547 GiB/s (SSD) and
5.579 GiB/s (host) at 256 MB chunks. Compute assumes 2 FLOPs per parameter per
token at an achievable 30 TFLOP/s; the V100 SXM2 FP16 peak is higher, so the
I/O-bound conclusion is conservative. The host column is empty when the model
does not fit host DRAM; 175B FP16 exceeds the SSD. The 30B FP16 fit leaves only
~8 GiB for activations and KV, so it is tight in practice.

## 6. What the numbers mean

**Loading.** A model stored on the SSD can be read at 2.55 GiB/s: 70B FP16 in
51 s, 175B FP8 in 64 s. If the model fits the combined HBM (64 GiB), that is a
normal sharded load; the SSD is the source. If it does not fit, it cannot be
made resident; it can only be streamed layer by layer while executing. The SSD
does not extend VRAM.

**Dense per-token execution.** Streaming every weight for every token is
I/O-bound by roughly 5,500–11,000×: 5–64 s per token against 0.5–12 ms of
compute. Prefetching and overlap cannot hide a two-order-of-magnitude gap.
Dense models beyond the combined HBM are not viable at interactive rates on this
tier.

**Layer prefetch.** Reading layer *i+1* while computing layer *i* only helps if
the layer fits HBM and the compute is long enough. For large dense models the
compute per layer is far shorter than the 0.1–0.4 s needed to read a
256 MB–1 GiB layer, so the schedule remains I/O-bound. It is useful for
checkpointing and for loading, not for token latency.

**Mixture of experts.** A 56B MoE with eight 7B experts and top-2 routing reads
about a quarter of its FP16 weights per token (~26 GiB), or 10.2 s/token at the
measured rate. This becomes viable only when a hot expert set stays in HBM or
host DRAM and the SSD serves misses; the storage tier alone is too slow.

**KV cache.** A 70B MHA cache is roughly 2.6 MB per token; fetching it from the
SSD costs about 1 ms at 2.55 GiB/s, small against the ~5 ms compute. Paged KV
offload is the most plausible interactive use: keep the hot pages in HBM and
fetch cold pages on demand. The 4 KiB granularity matches paged attention.

**Checkpoints.** FUA writes at 0.33 GiB/s write a 130 GiB checkpoint in about
6.6 minutes. This is a capacity use, not a latency one.

**Multi-GPU.** Four V100s provide 64 GiB; the SSD link is shared. Ranks open
distinct QIDs and load their shards in parallel, but aggregate SSD bandwidth
does not grow, so per-rank throughput falls roughly as 1/ranks. Shard first,
use host DRAM next, and use the SSD for what does not fit.

## 7. Discussion

The storage hierarchy on this host is roughly 900 GB/s HBM (specified),
5.58 GiB/s pinned host→HBM, and 2.55 GiB/s SSD→HBM. The SSD is 2.2× slower than
the host tier and orders of magnitude below HBM. Its advantage is capacity: it
holds models that neither VRAM nor host DRAM can. The host tier is the better
first offload for the 65–110 GiB range; the SSD is the tier beyond it and the
store for cold data.

MFlashKV's GPU-initiated path matters because the device, not the CPU, decides
what to fetch. It sustains 2.55 GiB/s from one queue with no per-I/O CPU
submission; the earlier queue benchmark shows one GPU queue beating a single CPU
job by 5.7× in 4K IOPS and edging the 12-job fio plateau (1.82 vs 1.63 GiB/s),
while four queues (1.22) sit inside the fio multi-job range. For expert routing or paged KV, that is the
right control point. The costs on V100 are the host doorbell relay, the host-DRAM staging hop,
and 4 KiB granularity. The untested `hbm=1` mode would remove the staging hop;
Hopper removes the relay.

## 8. Limitations

This is a storage-tier characterization, not a full model runtime. The 8 GiB
region is synthetic and pattern-filled; the real model would add a manifest,
tensor layout and a loader. The model-level times are analytic from measured
bandwidth and an estimated compute rate, not end-to-end transformer runs. We did
not test overlap of I/O and compute, a real MoE or KV workload, the HBM target,
or multi-process multi-GPU streaming. The SSD is a single DRAM-less client drive
on PCIe 3.0 x4; a datacenter drive or a wider link would change the absolute
rates. The fio comparison numbers come from the QD256 benchmark, not this streaming
test; the fio multi-job plateau varied between runs on this host (0.96 GiB/s
earlier, 1.58–1.63 now), so treat the exact multi-job figure as a range. FUA writes bound checkpoints; the measured prefill includes
them.

## 9. Related work

MFlashKV itself establishes the GPU-initiated local queue path; this report
measures its capacity-tier behavior. GPUDirect Storage also moves data between
NVMe and GPU memory, but through a filesystem and host API; the local backend
trades that for a raw block namespace. FlexGen and ZeRO-Infinity offload model
state to CPU and NVMe for LLM inference and training, generally with a host
runtime; our numbers show what a GPU-driven tier can add. PagedAttention and
vLLM page the KV cache in HBM; extending that page store to NVMe is the most
promising interactive use here. DeepSpeed's CPU offload is the closer tier at
112.6 GiB and 5.58 GiB/s.

## 10. Conclusion

A GPU-initiated NVMe path stores models far beyond VRAM and streams them at
2.55 GiB/s, but it does not make them fit. On four V100s the combined 64 GiB HBM
holds up to a 30B FP16 model; 70B FP8 spills to host DRAM; 70B FP16 and 175B FP8
require the SSD; 175B FP16 fits no tier. Dense per-token streaming is
I/O-bound by 5,500–11,000× and is not viable interactively. The viable uses are
loading, cold-data and checkpoint storage, expert prefetch with reuse, and paged
KV. Use host DRAM first; use the SSD for capacity and for GPU-initiated cold
fetches.

## Appendix: reproducing the measurements

```sh
make -j cuda-local DEPTH=256 ARCH=sm_70
sudo ALLOW_WRITE=1 SSD_BDF=0000:02:00.0 SSD_SERIAL=S7XLNF0Y747551 \
    GPU=3 REGION_MB=8192 CHUNKS=16,64,256,1024 ITERS=3 \
    bench/run_stream_bench.sh
```

Raw data: [`results/stream.json`](results/stream.json); charts:
[`results/plot.py`](results/plot.py). The 4 KiB queue and fio numbers are in `tests/COMPARISON.md`. The target was installed as
the system service; the benchmark stops it, loads a one-queue module and
restores the service afterwards.
