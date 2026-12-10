# Local backend tests and benchmark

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
wave, an out-of-range block and a zero-count batch.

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

Snapshot from one V100-SXM2-16GB (GPU 3, sm_70, host doorbell relay) and a
Samsung PM9C1a 256 GB (`0000:02:00.0`) on a bifurcated PCIe 3.0 x4 link. 4 KiB
requests, queue depth 256, batch 128 unless noted.

| workload | links | kIOPS | GiB/s | per-IO avg (us) |
|---|---:|---:|---:|---:|
| read, fused | 1 | 378.7 | 1.44 | 2.64 |
| read, fused | 4 | 565.7 | 2.16 | 1.77 |
| read, pipelined | 1 | 550.7 | 2.10 | 1.82 |
| read, pipelined | 4 | 749.6 | 2.86 | 1.33 |
| read, pipelined, batch 32 | 4 | 609.8 | 2.33 | 1.64 |
| read, pipelined, batch 300 | 4 | 726.2 | 2.77 | 1.38 |
| write, fused | 1 | 106.5 | 0.41 | 9.39 |
| write, fused | 4 | 66.7 | 0.25 | 14.98 |

Reads saturate near 2.9 GiB/s with four queues. The fused policy copies slots on
each CQ snapshot while they are still outstanding, so its `data_reads` counter is
larger than the number of requests (629,698 for 268,800 I/Os in the fused run);
pipelined reads copy each slot once (268,800). Writes carry NVMe FUA, so they are
media-synchronous and are limited to a few hundred MiB/s; extra queues do not
help and slightly hurt due to write-cache contention. All runs reported zero
failures and `nvme_submitted == nvme_completed`.
