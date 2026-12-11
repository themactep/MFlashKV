#!/usr/bin/env bash
# Build and install MFlashKV (CUDA local backend) on the current host.
# The installed target service takes exclusive ownership of SSD_BDF.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

: "${SSD_BDF:=0000:02:00.0}"
: "${SSD_SERIAL:?Set SSD_SERIAL to the target drive serial}"
: "${QUEUES:=8}"
: "${DEPTH:=256}"
: "${ARCH:=sm_70}"
: "${PREFIX:=/usr/local}"
: "${ENABLE:=1}"

[[ $EUID -eq 0 ]] || { echo "run as root" >&2; exit 1; }
[[ -e /sys/bus/pci/devices/$SSD_BDF ]] || { echo "no PCI device $SSD_BDF" >&2; exit 1; }

make -j"$(nproc)" cuda-local DEPTH="$DEPTH" ARCH="$ARCH"
make -j"$(nproc)" target TRANSPORT=local
BUILD="build/cuda-local/$ARCH/d$DEPTH"
[[ -x "$BUILD/read" && -x "$BUILD/write" && -x "$BUILD/bench" && -x "$BUILD/local_test" \
   && -x target/target_ctl && -f target/mflashkv_target.ko ]] || {
    echo "build artifacts missing under $BUILD or target/" >&2
    exit 1
}

install -d "$PREFIX/include/mflashkv" "$PREFIX/lib" "$PREFIX/bin" "$PREFIX/sbin" /etc/mflashkv
install -m644 include/mflashkv/batch.hpp include/mflashkv/nvme.hpp include/mflashkv/cuda.hpp \
    include/mflashkv/cuda_link.hpp include/mflashkv/target_uapi.h include/mflashkv/local_uapi.h \
    "$PREFIX/include/mflashkv/"
install -m644 "$BUILD/libmflashkv_cuda.a" "$PREFIX/lib/"
install -m755 "$BUILD/read" "$PREFIX/bin/mflashkv-read"
install -m755 "$BUILD/write" "$PREFIX/bin/mflashkv-write"
install -m755 "$BUILD/bench" "$PREFIX/bin/mflashkv-bench"
install -m755 "$BUILD/local_test" "$PREFIX/bin/mflashkv-test"
install -m755 "$BUILD/stream_bench" "$PREFIX/bin/mflashkv-stream"
install -m755 target/target_ctl "$PREFIX/sbin/mflashkv-target-ctl"
install -m755 scripts/mflashkv-target "$PREFIX/sbin/mflashkv-target"
install -m644 scripts/mflashkv-target.service /etc/systemd/system/mflashkv-target.service
install -d "$PREFIX/lib/pkgconfig" "$PREFIX/share/doc/mflashkv"
cat > "$PREFIX/lib/pkgconfig/mflashkv-cuda.pc" <<EOF
prefix=$PREFIX
includedir=\${prefix}/include
libdir=\${prefix}/lib

Name: mflashkv-cuda
Description: MFlashKV CUDA local NVMe initiator (local-only build)
Version: 0.1
Cflags: -I\${includedir}
Libs: -L\${libdir} -lmflashkv_cuda
Libs.private: -lcudart -lcuda -pthread
EOF
install -m644 INSTALL.md "$PREFIX/share/doc/mflashkv/INSTALL.md"
install -m644 docs/MULTI_GPU.md "$PREFIX/share/doc/mflashkv/MULTI_GPU.md"
install -m644 docs/LARGE_MODELS.md "$PREFIX/share/doc/mflashkv/LARGE_MODELS.md"
install -d "$PREFIX/share/doc/mflashkv/results"
install -m644 docs/results/*.svg docs/results/*.json docs/results/*.py "$PREFIX/share/doc/mflashkv/results/"

cat > /etc/mflashkv/target.conf <<EOF
# Managed by scripts/install-local.sh
BDF=$SSD_BDF
SERIAL=$SSD_SERIAL
QUEUES=$QUEUES
DEPTH=$DEPTH
EOF
chmod 644 /etc/mflashkv/target.conf

if command -v dkms >/dev/null 2>&1; then
    VER=1.0
    SRC=/usr/src/mflashkv-$VER
    rm -rf "$SRC"
    install -d "$SRC/target" "$SRC/include"
    install -m644 target/Makefile target/mflashkv_target.c target/target_ctl.c target/*.h "$SRC/target/"
    cp -a include/mflashkv "$SRC/include/"
    install -m644 dkms.conf "$SRC/dkms.conf"
    dkms remove -m mflashkv -v "$VER" --all >/dev/null 2>&1 || true
    dkms add "$SRC"
    dkms build -m mflashkv -v "$VER"
    rm -f "/lib/modules/$(uname -r)/extra/mflashkv_target.ko"
    depmod -a "$(uname -r)"
    dkms install -m mflashkv -v "$VER"
    depmod -a "$(uname -r)"
else
    echo "dkms not found; installing the module to /lib/modules/$(uname -r)/extra" >&2
    install -d "/lib/modules/$(uname -r)/extra"
    install -m644 target/mflashkv_target.ko "/lib/modules/$(uname -r)/extra/mflashkv_target.ko"
    depmod -a "$(uname -r)"
fi
systemctl daemon-reload

if [[ "$ENABLE" == 1 ]]; then
    systemctl enable mflashkv-target
    systemctl restart mflashkv-target
fi

echo "installed:"
echo "  library   $PREFIX/lib/libmflashkv_cuda.a"
echo "  headers   $PREFIX/include/mflashkv"
echo "  tools     $PREFIX/bin/mflashkv-{read,write,bench,test,stream}"
echo "  target    $PREFIX/sbin/mflashkv-target{,-ctl}"
echo "  module    $(modinfo -F filename mflashkv_target 2>/dev/null || echo 'DKMS mflashkv/1.0')"
echo "  config    /etc/mflashkv/target.conf (BDF=$SSD_BDF queues=$QUEUES depth=$DEPTH)"
[[ "$ENABLE" == 1 ]] && echo "  service   mflashkv-target (enabled, active)"
