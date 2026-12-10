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
| mflashkv, 1 queue | 444.6 | 1.70 |
| mflashkv, 2 queues | 411.6 | 1.57 |
| mflashkv, 4 queues | 315.6 | 1.20 |
| fio, 1 job | 85.0 | 0.32 |
| fio, 4 jobs | 218.1 | 0.83 |
| fio, 8 jobs | 251.4 | 0.96 |
| fio, 12 jobs | 252.1 | 0.96 |

One GPU queue does 5.2× a fio job. Four mflashkv queues beat a saturated 12-job
kernel path by about 25%. fio needs 8–12 CPU cores to reach 0.96 GiB/s and then
plateaus; mflashkv uses one queue plus one relay thread (none on Hopper).

## Durable writes and single-request latency

![Durable writes and latency](results/write-latency.svg)

| configuration | kIOPS | MiB/s |
|---|---:|---:|
| mflashkv, 1 queue | 85.1 | 332 |
| mflashkv, 2 queues | 107.2 | 419 |
| mflashkv, 4 queues | 109.8 | 429 |
| fio fsync, 4 jobs | 112.6 | 440 |
| fio write-back, 4 jobs | 325.2 | 1270 (not durable) |

mflashkv writes carry FUA; fio 3.41 here has no `--fua`, so `--sync=1` (fsync
per write, at least as expensive as FUA) is the durable comparison. They are at
parity. fio write-back is about 3× faster but does not provide the guarantee.

Single-request latency: read 43.7 us (mflashkv) vs 23.0 us (fio QD1); durable
write 700 us vs 718 us. The read gap is the two kernel launches plus the V100
host doorbell relay; sm_90 posts doorbells directly.

## What it means

- The win is **GPU-side queue management and CPU offload**, not a faster SSD.
- The kernel path costs about 11.7 us of CPU per 4 KiB read on this old
  E5-2697 v2; the GPU-polled path costs about 2.25 us per I/O. That is why one
  GPU queue competes with many CPU cores.
- Durable write throughput is at parity. Bulk non-durable write-back is faster
  but has different semantics.
- The read path stages SSD → host DRAM → GPU HBM. The untested `hbm=1` mode
  would remove the host staging hop; Hopper would also remove the relay.

## Caveats

- One host, one drive, 4 KiB, sequential per queue; results are a snapshot.
- fio runs one CPU thread per job; a newer CPU would narrow the read gap.
- `us/IO` in the benchmark tables is 1/IOPS; only the latency bars are
  round-trip measurements.
- Raw data: [`results/v100-pm9c1a.json`](results/v100-pm9c1a.json); charts:
  [`results/plot.py`](results/plot.py); harness and reproduction commands:
  [`README.md`](README.md).
