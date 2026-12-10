# Multi-GPU local NVMe

The CUDA local backend exposes one NVMe queue per `IoLink`. A link belongs to
one GPU; there is no automatic cross-device fan-out. Multi-GPU applications map
ranks to links and launch per device.

```text
GPU 0 -- link (QID 1) --+
GPU 1 -- link (QID 2) --+--> mflashkv_target --> namespace 1
GPU N -- link (QID N) --+
```

## What a link owns

`cuda::open_local_link({.gpu = r, .index = 0, .qid = q, ...})` sets CUDA device
`r`, maps the target's DRAM queue and slot pool into the process, registers them
on GPU `r`, and allocates the `DeviceLink` there. The link's `DeviceLink`,
requests, results and batch descriptors must stay on that GPU. Another GPU
cannot use the link.

`cuda::submit_batches` and `cuda::finish_batches` launch on the **current
device**. In one process:

1. `cudaSetDevice(r)`.
2. Open the links for rank `r`.
3. Build the `IoBatch` array and device inputs on `r`.
4. Launch submit/finish on `r`'s stream.

Alternatively run one process per rank (torchrun / MPI). Each process opens its
own file and QIDs; the target sees independent queues.

## QIDs and the service

The installed target has **8 QIDs** at depth 256
(`/etc/mflashkv/target.conf`); the module supports up to **160**. Each QID uses a
~20 KiB queue and a 1 MiB DRAM slot pool, so 160 QIDs is about 160 MiB.

```ini
# /etc/mflashkv/target.conf
QUEUES=16
```

After editing, `sudo systemctl restart mflashkv-target` reloads the module.
Re-running `scripts/install-local.sh` with `QUEUES=16` does the same.

Assign QIDs explicitly; there is no allocator:

```text
qid = 1 + rank * links_per_rank + link_index
```

A claim on a busy QID fails; a retired QID fails until the target is
reinitialized. A QID is **single-claim per target initialization**: closing a
link retires it. Open all links at job start and keep them for the process
lifetime. Between jobs, restart the service (all links must already be closed):

```sh
sudo systemctl restart mflashkv-target
```

If a rank crashes, its QID stays retired while the remaining ranks keep theirs;
a new rank can use a spare QID. A full reset needs every initiator closed.

## Launch sketch

```cpp
const int rank = /* global rank */;
const int links_per_rank = 2;
cudaSetDevice(rank);

std::vector<cuda::IoLink> links(links_per_rank);
for (int i = 0; i < links_per_rank; ++i) {
    cuda::LocalLinkOptions o;
    o.gpu = rank;
    o.index = 0;
    o.qid = uint32_t(1 + rank * links_per_rank + i);
    o.first_block = shard_base + uint64_t(i) * blocks_per_link;
    o.block_count = blocks_per_link;
    int rc = cuda::open_local_link(o, &links[i]);
    // handle rc; -EBUSY means another rank owns the QID
}
// Allocate IoBatch, requests, counts and results on device `rank`, enqueue
// submit -> finish on rank's stream, then close_link each link at shutdown.
```

`open_local_link` leaves the device set to `o.gpu`. Restore the previous device
if the surrounding code depends on it.

## Model-parallel patterns

| Pattern | Mapping |
|---|---|
| Tensor parallel | Each rank opens its own QID(s) and loads its shard into its GPU. All-gather stays on NVLink/P2P. |
| Pipeline parallel | Stage `i` reads its layer shard on GPU `i`; stages prefetch independently. |
| Data parallel / replicated weights | Reading N copies through N queues costs N× SSD traffic. Read once and broadcast over P2P/NVLink, or shard the reads. |
| KV cache / activation offload | One or more QIDs per GPU; the 4 KiB block size fits paged KV. Keep the links open for the model lifetime. |

The storage link is shared, so multi-GPU does not multiply bandwidth. It
parallelizes the per-rank work and removes CPU submission from the path.

## Bandwidth on this host

Cold 1 GB, 4 KiB, QD256, V100 + PM9C1a on PCIe 3.0 x4:

| queues | kIOPS | GiB/s |
|---:|---:|---:|
| 1 | 444.6 | 1.70 |
| 2 | 411.6 | 1.57 |
| 4 | 315.6 | 1.20 |

More queues slightly reduce aggregate 4K throughput on this drive; the SSD link
is the ceiling, not the GPU. Expect about 1.2 GiB/s aggregate with several
queues; a single queue alone reaches 1.70. Per-GPU share is roughly aggregate /
ranks. The
stock `nvme` + fio path plateaus around 0.96 GiB/s at 8–12 jobs; see
[the comparison](../tests/COMPARISON.md).

The protocol moves 4 KiB blocks, so a large model load is many 4K requests. The
current install stages SSD → host DRAM → GPU HBM; the untested `hbm=1` mode
would DMA directly into one GPU's HBM.

## Operational notes

- **CPU:** on V100 every link starts one busy-polling host relay thread. Eight
  links use eight threads (24 available here); more links need more cores or
  Hopper, where the GPU posts doorbells and no relay thread exists.
- **Permissions:** each rank needs root or `CAP_SYS_RAWIO` and access to
  `/dev/mflashkv_target`. In containers, pass the device node and the
  capability; there is no network daemon.
- **Arbitration:** the target uses round-robin across QIDs. Weighted
  arbitration is a module option (`arbitration=wrr`, queue priorities/weights),
  not configured by the installer.
- **NUMA:** the target allocates staging memory on the SSD's node. This host is
  single-socket; on multi-socket hosts the GPU copy may cross nodes.
- **Boot drive:** only the configured BDF is taken over. The service leaves the
  boot drive alone.
- **Tests and benchmark:** stop the service before running
  `tests/run_local_test.sh` or `bench/run_local_bench.sh`; they load and unload
  the module themselves.
- **Kernel updates:** re-run `scripts/install-local.sh` to rebuild the module.

## Checklist

1. Size `QUEUES` for `ranks × links_per_rank` plus spares.
2. Assign disjoint QID ranges per rank; open after the target starts.
3. `cudaSetDevice` per rank; launch submit/finish per device.
4. Keep links open for the job; restart the target between jobs.
5. Read replicated data once and broadcast on NVLink/P2P.
6. Expect about 1.2 GiB/s aggregate with several queues (1.70 with one), shared by all ranks.
