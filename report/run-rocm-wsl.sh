#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 3 ]; then
    echo "Usage: bash run-rocm-wsl.sh PYTHON WSL_LIB_DIR PYTHON_ARGS..." >&2
    exit 2
fi

python=$1
libraries=$(cd -- "$2" && pwd)
shift 2

for library in libhsa-runtime64.so.1 librocdxg.so.1 librocprofiler-register.so.0 libnuma.so.1; do
    if [ ! -f "$libraries/$library" ]; then
        echo "Missing WSL runtime library $libraries/$library" >&2
        exit 1
    fi
done

export HSA_ENABLE_DXG_DETECTION=1
export ROCPROFILER_REGISTER_ENABLED=0
export LD_LIBRARY_PATH="$libraries:/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LD_PRELOAD="$libraries/libhsa-runtime64.so.1:$libraries/librocdxg.so.1${LD_PRELOAD:+:$LD_PRELOAD}"
exec "$python" "$@"
