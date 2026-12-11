#!/usr/bin/env bash
# Benchmark the CUDA local backend across one or more NVMe queue pairs.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

: "${SSD_BDF:=0000:02:00.0}"
: "${SSD_SERIAL:?Set SSD_SERIAL to the drive serial}"
: "${GPU:=3}"
: "${QID_BASE:=1}"
: "${LINKS:=4}"
: "${BATCH:=128}"
: "${ITERS:=200}"
: "${MODE:=read}"
: "${POLICY:=fused}"
: "${BUILD:=build/cuda-local/sm_70/d256}"

[[ $EUID -eq 0 ]] || { echo "run as root" >&2; exit 1; }
[[ ${ALLOW_WRITE:-0} == 1 ]] || { echo "Set ALLOW_WRITE=1: the benchmark writes its blocks" >&2; exit 1; }
[[ -x "$BUILD/bench" ]] || { echo "Build first: make -j cuda-local DEPTH=256 ARCH=sm_70" >&2; exit 1; }
QUEUES=$((QID_BASE + LINKS - 1))
[[ $QUEUES -le 160 ]] || { echo "LINKS too large for the target's QID limit" >&2; exit 1; }

WAS_SERVICE=0
if systemctl is-active --quiet mflashkv-target; then
    WAS_SERVICE=1
    systemctl stop mflashkv-target
fi
stop_target() {
    for _ in 1 2 3 4 5 6 7 8 9 10; do
        target/target_ctl stop 0 >/dev/null 2>&1 || true
        rmmod mflashkv_target >/dev/null 2>&1 && return 0
        sleep 0.2
    done
    return 0
}
cleanup() {
    stop_target
    if [[ -e /sys/bus/pci/devices/$SSD_BDF && ! -e /sys/bus/pci/devices/$SSD_BDF/driver ]]; then
        echo "$SSD_BDF" > /sys/bus/pci/drivers/nvme/bind 2>/dev/null || true
    fi
    if [[ $WAS_SERVICE == 1 ]]; then
        systemctl start mflashkv-target >/dev/null 2>&1 || true
    fi
}
trap cleanup EXIT

if lsmod | grep -q '^mflashkv_target '; then
    stop_target
fi

if [[ -e /sys/bus/pci/devices/$SSD_BDF/driver ]]; then
    echo "$SSD_BDF" > /sys/bus/pci/drivers/nvme/unbind
fi

insmod target/mflashkv_target.ko bdfs="$SSD_BDF" serials="$SSD_SERIAL" \
    queue_count="$QUEUES" queue_depth=256

"$BUILD/bench" --local "$GPU" 0 "$QID_BASE" "$LINKS" "$BATCH" "$ITERS" "$MODE" "$POLICY"
