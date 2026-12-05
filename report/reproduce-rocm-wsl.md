# Reproduce the published ROCm run

The published comparison used a Radeon RX 9070 on Ubuntu 26.04.1 under WSL2, Python 3.14.10, PyTorch 2.14.1+rocm7.2, torchvision 0.29.1+rocm7.2, and HIP 7.2.53211. The WSL launcher loads four specific runtime libraries. The README backend table covers general setup. See the [AMD WSL guide](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/wsl/howto_wsl.html) for a compatible Windows driver and working WSL GPU access.

Download `CSC671-200-Epoch-Results.zip` from the [release](https://github.com/dsims4/csc671-classification/releases/tag/200-epoch-suite) and extract it. It contains the package freeze, dataset CSV checksums, and the launcher. Set `RUN_FILES` to the absolute path of the extracted folder. From the repository root, use the tagged code for the reported results.

```bash
git switch --detach 200-epoch-suite
python3.14 -m venv artifacts/rocm72-venv
source artifacts/rocm72-venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/rocm7.2 \
  'torch==2.14.1+rocm7.2' 'torchvision==0.29.1+rocm7.2' 'triton-rocm==3.8.0'
awk '!/^(torch|torchvision|triton-rocm)==/' "$RUN_FILES/packages.txt" > artifacts/rocm72-packages.txt
python -m pip install -r artifacts/rocm72-packages.txt
python -m pip check
```

Fetch the runtime libraries from their vendor packages. The commands extract the packages under `artifacts/` without installing them system-wide.

```bash
package_dir="$PWD/artifacts/rocm72-debs"
library_dir="$PWD/artifacts/rocm72-libraries"
mkdir -p "$package_dir" "$library_dir"

extract_runtime() (
    set -e
    package="$package_dir/$3.deb"
    payload="$package_dir/$3"
    curl -fsSL "$1" -o "$package"
    printf '%s  %s\n' "$2" "$package" | sha256sum --check --strict
    dpkg-deb -x "$package" "$payload"
    cp -L -- "$payload/$4" "$library_dir/${4##*/}"
)

extract_runtime \
  'https://repo.radeon.com/rocm/apt/7.2.1/pool/main/h/hsa-rocr/hsa-rocr_1.18.0.70201-81~24.04_amd64.deb' \
  680cf1dec896732a7a3324eb5650ec9ffdca95f152bbb891dea7799206a9adc5 \
  hsa opt/rocm-7.2.1/lib/libhsa-runtime64.so.1
extract_runtime \
  'https://repo.radeon.com/rocm/apt/7.2.1/pool/main/r/rocprofiler-register/rocprofiler-register_0.6.0.70201-81~24.04_amd64.deb' \
  027f3ba3fff5f226cb9e4ec8b9fe4d5c2bc5b55db6ad292efc2d77cbcaad8d81 \
  profiler opt/rocm-7.2.1/lib/librocprofiler-register.so.0
extract_runtime \
  'https://github.com/ROCm/librocdxg/releases/download/v1.2.0/rocdxg-roct_1.2.0_amd64.deb' \
  3ed9526719290cd8f590150dad8ea0f234fa779bea6a4c9a8449d7ae6b8cfb6e \
  rocdxg opt/rocm/lib/librocdxg.so.1
extract_runtime \
  'https://archive.ubuntu.com/ubuntu/pool/main/n/numactl/libnuma1_2.0.19-1build1_amd64.deb' \
  af7bc28b60948609a36719c249a89aef834812833909774538c19f9d984bef31 \
  numa usr/lib/x86_64-linux-gnu/libnuma.so.1
ln -sf libhsa-runtime64.so.1 "$library_dir/libhsa-runtime64.so"
ln -sf librocdxg.so.1 "$library_dir/librocdxg.so"
```

Check that PyTorch selects the RX 9070 and passes the synthetic convolution step. Download and verify the dataset, then run the comparison from a fresh trial directory.

```bash
runner="$RUN_FILES/reproduction/run-rocm-wsl.sh"
bash "$runner" artifacts/rocm72-venv/bin/python "$library_dir" environment.py --device cuda
python -m pipeline.data_ingestion
sha256sum --check "$RUN_FILES/dataset-manifests.sha256"
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg \
  bash "$runner" artifacts/rocm72-venv/bin/python "$library_dir" main.py
```

The release also provides the weights used for the official test. Download `CSC671-Selected-Checkpoint.pt` to `artifacts/released-model/` and use the command below. It evaluates on CPU and writes `test.json` beside the weights.

```bash
python -m pipeline.testing artifacts/released-model/CSC671-Selected-Checkpoint.pt
```

The `200-epoch-suite` tag uses the original shuffles and produces the results in the report. Development on `main` uses independent shuffle streams and requires a fresh trial directory.
