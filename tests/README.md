# Local backend tests and benchmark

Charts and the stock-driver comparison: [COMPARISON.md](COMPARISON.md). The
tracked SVGs are generated from `results/v100-pm9c1a.json` by
`python3 results/plot.py` (matplotlib).

These tools take over one dedicated, offline NVMe controller. They write 4 KiB
blocks, so run them only on a drive whose contents may be destroyed. The scripts
unbind the native `nvme` driver, load `mflashkv_target.ko`, run the tool, stop
the target, unload the module and rebind the driver.

Build for the installed GPU:

```sh
make -j cuda-local DEPTH=256 ARCH=sm_90   # Hopper
make -j cuda-local DEPTH=256 ARCH=sm_70   # V100/Volta
```

## Functional test

Claims one QID and checks writes, fused/pipelined reads, a batch larger than one
wave, an out-of-range block and a zero-count batch. It also asserts the device
counters: 625 submitted/completed commands, 308 write pages and at least 317
read pages, with zero failures.

```sh
sudo ALLOW_WRITE=1 SSD_BDF=0000:02:00.0 SSD_SERIAL=S7XLNF0Y747551 \
    tests/run_local_test.sh
```

Useful overrides: `GPU` (default 3), `QID` (default 1), `BUILD` (default
`build/cuda-local/sm_70/d256`).

## Benchmark

Opens `LINKS` queue pairs and reports throughput and per-IO latency for 1, 2, 4,
... links. Read mode first writes the blocks and then benchmarks reads.

```sh
sudo ALLOW_WRITE=1 SSD_BDF=0000:02:00.0 SSD_SERIAL=S7XLNF0Y747551 \
    LINKS=4 BATCH=128 ITERS=300 MODE=read POLICY=fused \
    bench/run_local_bench.sh
```

`MODE` is `read` or `write`; `POLICY` is `fused` or `pipelined`. The printed
device counters (`nvme_submitted`, `nvme_completed`, `data_reads`,
`data_writes`, `sq_doorbells`, `cq_doorbells`, `batches`, `failures`) come from
`cuda::link_statistics` after the stream is synchronized.

## Measured results

V100-SXM2-16GB (GPU 3, sm_70, host doorbell relay) + Samsung PM9C1a 256 GB
(`0000:02:00.0`, PCIe 3.0 x4 after bifurcation). 4 KiB requests, queue depth
256. `us/IO` is `batch_us/(links*batch)`, i.e. 1/IOPS at that concurrency; it is
not the round-trip latency.

### Cold 1 GB reads

Each link owns a distinct 256 MB range; the 64 MB and 1 GB runs agree. fio runs
on the stock `nvme` driver with io_uring, `direct=1`, QD256.

| configuration | kIOPS | GiB/s | notes |
|---|---:|---:|---|
| mflashkv, 1 link, batch 65536 | 444.6 | 1.70 | one queue |
| mflashkv, 2 links | 411.6 | 1.57 | |
| mflashkv, 4 links | 315.6 | 1.20 | |
| fio, 1 job QD256 | 85.0 | 0.32 | CPU-submission limited |
| fio, 4 jobs QD256 | 218.1 | 0.83 | |
| fio, 8 jobs QD256 | 251.4 | 0.96 | plateaus |
| fio, 12 jobs QD256 | 252.1 | 0.96 | plateaus |

The single-request round-trip (`BATCH=1 LINKS=1`) is 43.7 us on mflashkv versus
23.0 us for fio QD1. The two kernel launches and the host doorbell relay cost
the V100 path here; on sm_90 the GPU posts doorbells directly.

```sh
sudo fio --name=read --filename=/dev/nvme1n1 --direct=1 --rw=read --bs=4k \
    --ioengine=io_uring --iodepth=256 --numjobs=4 --size=256M \
    --offset_increment=256M --runtime=10 --time_based --group_reporting
```

### Durable writes

mflashkv writes carry FUA. fio 3.41 here has no `--fua`, so the durable
comparison is `--sync=1` (fsync per write), which is at least as expensive as
FUA. 64 MB working set.

| configuration | kIOPS | MiB/s | latency |
|---|---:|---:|---|
| mflashkv 1 link, batch 4096 | 85.1 | 332 | |
| mflashkv 2 links | 107.2 | 419 | |
| mflashkv 4 links | 109.8 | 429 | |
| fio 4 jobs QD256, `--sync=1` | 112.6 | 440 | 9.1 ms clat |
| mflashkv single request | 1.4 | 5.6 | 700 us |
| fio QD1 `--sync=1` | 1.3 | 5.3 | 718 us |
| fio 4 jobs QD256, write-back | 325.2 | 1270 | not durable |

Durable writes are at parity. Non-durable fio write-back is about 3x faster but
does not provide the FUA guarantee.

### Cache-hot small working set

The earlier 512 KB-per-link measurements are cache-hot: 550.7 kIOPS on one link
and 749.6 kIOPS (2.86 GiB/s) on four links for pipelined reads. They show the
queue/relay overhead, not media throughput.

**Takeaway:** on this V100 the GPU path's gain is per-queue efficiency and CPU
offload. One GPU queue reaches 444 kIOPS where a stock fio job reaches 85 kIOPS,
and four mflashkv queues beat a 12-job kernel path by about 25% on a cold 1 GB
range. Durable writes are at parity; single-request read latency is worse on
V100 because of the relay and the two kernel launches.
