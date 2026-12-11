# V100 local NVMe: mflashkv vs the stock kernel path

Snapshot from one host: Tesla V100-SXM2-16GB (GPU 3, sm_70, host doorbell
relay), Samsung PM9C1a 256 GB at `0000:02:00.0` on a bifurcated PCIe 3.0 x4
link. 4 KiB requests, queue depth 256, direct I/O. The baseline is fio 3.41 on
the stock `nvme` driver with io_uring. The mflashkv path uses the default
host-DRAM staging target (not `hbm=1`).

Reads use a cold 1 GB working set, each queue a distinct 256 MB range. Writes
use 64 MB. `us/IO` is `batch time / (queues × batch)`, i.e. **1/IOPS at that
concurrency**; it is not the round-trip latency. Latency bars are `batch=1`
and one queue versus fio at QD1.

## Reads

![Cold 4 KiB read throughput](results/read-throughput.svg)

| configuration | kIOPS | GiB/s |
|---|---:|---:|
| mflashkv, 1 queue | 477.4 | 1.82 |
| mflashkv, 2 queues | 445.5 | 1.70 |
| mflashkv, 4 queues | 321.0 | 1.22 |
| fio, 1 job | 83.8 | 0.32 |
| fio, 4 jobs | 257.3 | 0.98 |
| fio, 8 jobs | 414.7 | 1.58 |
| fio, 12 jobs | 426.6 | 1.63 |

One GPU queue does 5.7× a single fio job and edges the 12-job plateau (1.82 vs
1.63 GiB/s). Four mflashkv queues (1.22 GiB/s) sit inside the fio multi-job
range; the gain is per-queue efficiency and CPU offload, not four-queue
aggregate. fio needs 8–12 CPU cores to reach 1.58–1.63 GiB/s;
mflashkv uses one queue plus one relay thread (none on Hopper).

## Durable writes and single-request latency

![Durable writes and latency](results/write-latency.svg)

| configuration | kIOPS | MiB/s |
|---|---:|---:|
| mflashkv, 1 queue | 85.8 | 335 |
| mflashkv, 2 queues | 108.7 | 425 |
| mflashkv, 4 queues | 110.2 | 430 |
| fio fsync, 4 jobs | 113.3 | 442 |
| fio write-back, 4 jobs | 335.0 | 1309 (not durable) |

mflashkv writes carry FUA; fio 3.41 here has no `--fua`, so `--sync=1` (fsync
per write, at least as expensive as FUA) is the durable comparison. They are at
parity. fio write-back is about 3× faster but does not provide the guarantee.

Single-request latency: read 43.8 us (mflashkv) vs 29.9 us (fio QD1); durable
write 697 us vs 705 us. The read gap is the two kernel launches plus the V100
host doorbell relay; sm_90 posts doorbells directly.

## What it means

- The win is **GPU-side queue management and CPU offload**, not a faster SSD.
- A single fio job costs about 11.9 us per 4 KiB read on this old E5-2697 v2;
  the GPU-polled path costs about 2.1 us per I/O. One GPU queue therefore edges
  the 12-job kernel plateau at far lower CPU cost, while four queues sit inside
  the fio multi-job range.
- Durable write throughput is at parity. Bulk non-durable write-back is faster
  but has different semantics.
- The read path stages SSD → host DRAM → GPU HBM. The untested `hbm=1` mode
  would remove the host staging hop; Hopper would also remove the relay.

## Caveats

- One host, one drive, 4 KiB, sequential per queue; results are a snapshot.
- The fio multi-job read plateau moved between runs on this host (0.96 GiB/s
  earlier, 1.58–1.63 now), likely drive/thermal/CPU state. The per-queue
  comparison is stable; treat the exact multi-job figure as a range.
- fio runs one CPU thread per job; a newer CPU would narrow the read gap.
- `us/IO` in the benchmark tables is 1/IOPS; only the latency bars are
  round-trip measurements.
- Raw data: [`results/v100-pm9c1a.json`](results/v100-pm9c1a.json); charts:
  [`results/plot.py`](results/plot.py); harness and reproduction commands:
  [`README.md`](README.md).
