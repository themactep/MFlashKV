#!/usr/bin/env bash
# Stream a large synthetic weight region from the local SSD in layer-sized
# chunks, then copy the same chunks from pinned host DRAM. Restores the target
# service when it was active.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

: "${SSD_BDF:=0000:02:00.0}"
: "${SSD_SERIAL:?Set SSD_SERIAL to the drive serial}"
: "${GPU:=3}"
: "${REGION_MB:=8192}"
: "${CHUNKS:=16,64,256,1024}"
: "${ITERS:=3}"
: "${BUILD:=build/cuda-local/sm_70/d256}"

[[ $EUID -eq 0 ]] || { echo "run as root" >&2; exit 1; }
[[ ${ALLOW_WRITE:-0} == 1 ]] || { echo "Set ALLOW_WRITE=1: the benchmark writes ${REGION_MB} MB" >&2; exit 1; }
[[ -x "$BUILD/stream_bench" ]] || { echo "Build first: make -j cuda-local DEPTH=256 ARCH=sm_70" >&2; exit 1; }

WAS_ACTIVE=0
if systemctl is-active --quiet mflashkv-target; then
    WAS_ACTIVE=1
    systemctl stop mflashkv-target
fi

cleanup() {
    target/target_ctl stop 0 >/dev/null 2>&1 || true
    rmmod mflashkv_target >/dev/null 2>&1 || true
    if [[ -e /sys/bus/pci/devices/$SSD_BDF && ! -e /sys/bus/pci/devices/$SSD_BDF/driver ]]; then
        echo "$SSD_BDF" > /sys/bus/pci/drivers/nvme/bind 2>/dev/null || true
    fi
    if [[ $WAS_ACTIVE == 1 ]]; then
        systemctl start mflashkv-target || true
    fi
}
trap cleanup EXIT

if [[ -e /sys/bus/pci/devices/$SSD_BDF/driver ]]; then
    echo "$SSD_BDF" > /sys/bus/pci/drivers/nvme/unbind
fi

insmod target/mflashkv_target.ko bdfs="$SSD_BDF" serials="$SSD_SERIAL" \
    queue_count=1 queue_depth=256

"$BUILD/stream_bench" --local "$GPU" 0 1 0 "$REGION_MB" "$CHUNKS" "$ITERS" ssd
"$BUILD/stream_bench" --local "$GPU" 0 1 0 "$REGION_MB" "$CHUNKS" "$ITERS" host
