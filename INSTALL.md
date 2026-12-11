# Install MFlashKV locally

This installs the CUDA local backend as the machine's NVMe path for one
dedicated, offline drive. The target service takes exclusive ownership of that
controller; Linux loses block access to it while the service is active.

## Build and install

```sh
sudo SSD_BDF=0000:02:00.0 SSD_SERIAL=S7XLNF0Y747551 QUEUES=8 \
    scripts/install-local.sh
```

The installer builds `libmflashkv_cuda.a` (local-only), the examples, the test
and benchmark, and the target module, then installs:

| Path | Contents |
|---|---|
| `/usr/local/include/mflashkv` | CUDA local and UAPI headers |
| `/usr/local/lib/libmflashkv_cuda.a` | static initiator library |
| `/usr/local/bin/mflashkv-{read,write,bench,test,stream}` | examples, benchmark and streaming tools |
| `/usr/local/sbin/mflashkv-target` | load/stop/restart/status helper |
| `/usr/local/sbin/mflashkv-target-ctl` | target control (`query`, `stop`) |
| `/lib/modules/$(uname -r)/updates/dkms/` | kernel module (DKMS-managed) |
| `/etc/mflashkv/target.conf` | BDF, serial, queue count and depth |
| `/etc/systemd/system/mflashkv-target.service` | boot-time target |

The service is enabled and started. The configuration is generated from the
environment variables; `QUEUES` defaults to 8 and `DEPTH` to 256. Set
`ENABLE=0` to install without starting the service. The module is registered
with DKMS as `mflashkv/1.0`, so a new kernel rebuilds and installs it
automatically.

## Service control

```sh
sudo mflashkv-target status     # module, first QID and nvme driver state
sudo mflashkv-target load       # unbind nvme and load the target
sudo mflashkv-target stop       # stop the target, unload, rebind nvme
sudo mflashkv-target restart    # reinitialize every QID
```

`mflashkv-target stop` fails if an initiator still holds a QID; close the
application first. A QID is single-claim per target initialization: after an
application session, run `systemctl restart mflashkv-target` (or the helper's
`restart`) before the next session.

While the service is active the drive is absent from `lsblk`. Stop the service
to return it to the stock `nvme` driver:

```sh
sudo systemctl stop mflashkv-target
```

## Using the API

Compile with pkg-config (the static library needs the private flags):

```sh
c++ -std=c++17 app.cc $(pkg-config --static --cflags --libs mflashkv-cuda) -o app
```

Or spell them out:

```sh
c++ -std=c++17 -I/usr/local/include app.cc -L/usr/local/lib -lmflashkv_cuda \
    -lcudart -lcuda -pthread -o app
```

A local link claims one QID (root is required: the device node is `0600` and the
target checks `CAP_SYS_RAWIO`). Multi-GPU mapping and QID planning:
[`docs/MULTI_GPU.md`](docs/MULTI_GPU.md), installed as
`/usr/local/share/doc/mflashkv/MULTI_GPU.md`. The large-model feasibility
report is [`docs/LARGE_MODELS.md`](docs/LARGE_MODELS.md), installed as
`/usr/local/share/doc/mflashkv/LARGE_MODELS.md`. Use `cuda::open_local_link` with the GPU, target
index, QID and block range, submit `IoBatch` descriptors, and close the link
with `cuda::close_link`. See `include/mflashkv/cuda.hpp` and
`examples/cuda/common.hpp`.

```sh
sudo mflashkv-write --local 3 0 1 0 /tmp/input.bin   # GPU 3, index 0, QID 1
sudo mflashkv-read  --local 3 0 2 0 /tmp/output.bin
```

## Tests and benchmark

The test and benchmark scripts manage the module themselves, so stop the
service first:

```sh
sudo systemctl stop mflashkv-target
sudo ALLOW_WRITE=1 SSD_BDF=0000:02:00.0 SSD_SERIAL=S7XLNF0Y747551 \
    /path/to/MFlashKV/tests/run_local_test.sh
```

## Kernel updates

The target module is registered with DKMS as `mflashkv/1.0`. The dkms kernel
hook builds and installs it when a new kernel is installed, and the
`mflashkv-target` service loads it at boot.

```sh
dkms status -m mflashkv
```

If a build fails, inspect the per-kernel log under `/var/lib/dkms/mflashkv/1.0/`
and rebuild with `dkms build -m mflashkv -v 1.0 -k <kernel>`. The userspace
library and tools do not depend on the kernel version; re-run the installer when
the source changes. The functional test and benchmarks are not run
automatically: they take over the drive and write data.

## Uninstall

```sh
sudo systemctl disable --now mflashkv-target
sudo dkms remove -m mflashkv -v 1.0 --all || true
sudo rm -rf /usr/src/mflashkv-1.0
sudo rm -f /lib/modules/$(uname -r)/extra/mflashkv_target.ko
sudo depmod -a
sudo rm -rf /usr/local/include/mflashkv /usr/local/lib/libmflashkv_cuda.a \
    /usr/local/bin/mflashkv-{read,write,bench,test,stream} \
    /usr/local/sbin/mflashkv-target /usr/local/sbin/mflashkv-target-ctl \
    /etc/mflashkv /etc/systemd/system/mflashkv-target.service
```
