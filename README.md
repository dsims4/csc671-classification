# csc671-classification

Train a compact Conv2d classifier from scratch on Kaggle's German Traffic Sign Recognition Benchmark (GTSRB), aiming for high accuracy with low compute, memory use, and overfitting.

## Environment setup

Use Python **3.14.10**, pinned in `.python-version`, and a separate local virtual environment on each machine. Choose the PyTorch build for your hardware.

OpenAI Codex assisted with environment setup, package installation, version documentation, and hardware compatibility checks to speed up training and testing workflows. This acknowledgment covers environment setup only.

On macOS or Linux:

```bash
git clone https://github.com/dsims4/csc671-classification.git
cd csc671-classification
python3.14 -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell, use `py -3.14 -m venv .venv` and `.venv\Scripts\Activate.ps1`. Verify `python --version` is 3.14.10. If using pyenv, install the pinned version first. `.venv` is local and ignored by Git.

Install **one** PyTorch backend below before installing the remaining requirements. Start with a fresh virtual environment when changing backends.

For Intel Macs, use the team's [Colab notebook](https://colab.research.google.com/drive/1SspAD3_3kgcBSRhKoVFy0t8CvKG9wIZo?usp=sharing) for the pinned training setup.

| Hardware                  | Platform                                             | Install command |
|---------------------------|------------------------------------------------------| --- |
| Apple Silicon, MPS or CPU | macOS 14+                                            | `python -m pip install -r requirements-torch.txt` |
| CPU                       | Supported Linux or Windows                           | `python -m pip install -r requirements-torch.txt --index-url https://download.pytorch.org/whl/cpu` |
| NVIDIA GPU, CUDA 13.2     | Supported Linux or Windows, compatible GPU and driver | `python -m pip install -r requirements-torch.txt --index-url https://download.pytorch.org/whl/cu132` |
| AMD GPU, ROCm 7.14        | Supported Linux x86_64, compatible GPU and driver    | `python -m pip install -r requirements-torch.txt --index-url https://download.pytorch.org/whl/rocm7.14` |

These are available wheel combinations, not a guarantee that every GPU or operating system is supported. Check the [PyTorch installation guidance](https://pytorch.org/get-started/locally/) and [AMD compatibility matrix](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html) against the actual machine. CPU is the fallback on supported systems. Native Windows ROCm and Intel macOS are not covered by these pinned installation commands.

For the published RX 9070 run, use the [recorded WSL2 setup](report/reproduce-rocm-wsl.md) with PyTorch 2.14.1, ROCm 7.2, and the `200-epoch-suite` tag.

Then install the shared packages and check the environment:

```bash
python -m pip install -r requirements.txt
python -m pip check
python environment.py
```

`requirements.txt` includes the framework pins from `requirements-torch.txt`. Installing the backend first preserves its matching `+cpu`, `+cu132`, or `+rocm7.14` build. Do not copy `.venv` between machines.

## Package versions

Direct dependencies are pinned below and in the requirements files. Transitive dependencies are resolved by pip; save a full freeze with each experiment for an exact environment record.

| Package | Version | Purpose |
| --- | --- | --- |
| torch | 2.15.0 | Conv2d layers, automatic gradients, optimizers, device support |
| torchvision | 0.29.2 | Image conversion and augmentation; custom dataset loading |
| numpy | 2.5.5 | Array operations and dataset statistics |
| pandas | 3.1.1 | Image paths and class labels in DataFrames |
| pillow | 13.0.0 | Image decoding and RGB conversion |
| scikit-learn | 1.9.1 | Grouped validation split, class metrics, confusion matrix |
| matplotlib | 3.11.2 | Learning curves and error plots |
| kagglehub | 1.0.3 | Download the Kaggle dataset |
| tqdm | 4.70.1 | Training and loading progress |

Use Python's built-in `csv`, `json`, and `pathlib` for metadata, settings, and paths. Experiment records can use CSV/JSON without a separate tracking service.

## Hardware and compatibility

Record each teammate's hardware with `environment.py`. It reports hardware, runtimes, and package versions and checks a synthetic Conv2d training step.

```bash
mkdir -p artifacts
python environment.py > artifacts/environment.json
python -m pip freeze > artifacts/packages.txt
python environment.py --device cpu
```

On Windows, create `artifacts` with `New-Item -ItemType Directory -Force artifacts`. Keep NVIDIA or AMD driver versions alongside the report, using the machine's `nvidia-smi` or `amd-smi` output when available. A CPU wheel cannot verify an installed GPU's accelerator support.

`get_device()` in `environment.py` selects CUDA/ROCm, then MPS, then CPU; explicit `--device` requests fail clearly when unavailable. ROCm uses PyTorch's `cuda` device API and is identified by `torch.version.hip`, as described in the [HIP semantics](https://docs.pytorch.org/docs/2.15/notes/hip.html).

## Dataset

Use [GTSRB on Kaggle](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign): 43 classes, with an expected 39,209 training images and 12,630 test images. Verify these counts, labels, and paths after download. This is classification of cropped signs.

Run the data stages from the repository root. The ingestion module uses KaggleHub to download the files to `data/gtsrb/`.

```bash
python -m pipeline.data_ingestion
python -m pipeline.data_validation
python -m pipeline.data_preparation
python -m pipeline.data_normalization
```

`Train.csv` and `Test.csv` supply the labels and relative paths for `Train/` and `Test/`. `Meta/` and `Meta.csv` supply class references. Record the dataset version and file hashes with the experiment. If Kaggle requires authentication, use `kagglehub.login()` locally. Keep credentials outside Git.

Each training filename identifies its class, track, and frame. Validation checks that its class matches the CSV label and directory. Preparation keeps each `(class, track)` group in one fold so validation measures performance on physical signs held out from training. It uses one of five folds for validation, with seed `42` and approximate class stratification. The official test set is reserved for final evaluation. [Original benchmark documentation](https://github.com/houbensebastian/GermanTrafficSignBenchmarks)

The DataFrames hold paths and integer class labels. The loader decodes images on demand and uses bilinear resizing to produce uniform 32 × 32 RGB inputs for batching. Normalization divides pixel values by `255.0`, then subtracts the mean and divides by the population standard deviation for each channel. The statistics come from the training fold and are reused for validation and testing.

## Default comparison suite

After setup and download, run this from the repository root.

```bash
python main.py
```

The suite compares 42 settings across three paired seeds for 126 trials,
each with 200 epochs. A sweep changes one setting at a time. Use
`python main.py --factor pooling` to run just the pooling sweep.
`python main.py --suite` and `python -m pipeline.sweeps` also run all four.

| Factor | Settings tested | Baseline |
| --- | --- | --- |
| `pooling` | 13 mixes from 0% to 100% max, including 25% and 75% | 100% max |
| `kernel` | 10 odd first-kernel sizes from 1×1 to 19×19 | 3×3 |
| `width` | 8, 12, 16, 20, 24, 32, 40, 48, 56, 64 second-layer filters | 32 |
| `learning-rate` | 12 SGD rates from 0.001 to 0.2 | 0.01 |

For a 25% max pooling mix, each window outputs 25% of its maximum plus 75%
of its average. In all four sweeps, models use the same track split and 64 images
per batch. Within each of the three paired seeds, trials see
images in the same order. They also share the initial weights for layers with
matching shapes. All four sweeps share one baseline.

Each finished sweep replaces `loss.png`, `accuracy.png`, `f1.png`, and
`metrics.json` in its folder under `artifacts/results/`. In each figure, a
faint dot shows one seed, the solid line shows the mean, and the dashed line shows
the baseline mean. Use mean validation loss at epoch 200 to compare settings.
The official test set is reserved for the selected configuration.

- **Loss** goes down as the model assigns more probability to the correct sign class.
- **Accuracy** is the fraction of images the model classified correctly.
- **Macro F1** averages the F1 scores across all 43 classes, giving each class
  equal weight. F1 balances precision and recall.

If a sweep is interrupted, run `python main.py --resume PATH` with its printed
trial directory to reuse completed trials on the same dataset, runtime, and
epoch budget. The trial directory must also use the same shuffle protocol.

### 200-epoch ROCm results

The 126 trials ran on a Radeon RX 9070 using PyTorch 2.14.1 with ROCm 7.2
under WSL2. Each row shows the setting with the lowest mean validation loss
across three seeds at epoch 200.

| Sweep | Best setting | Validation loss | Accuracy | Macro F1 |
| --- | --- | ---: | ---: | ---: |
| Baseline | Default settings | 0.8996 | 88.95% | 0.8029 |
| Pooling | 100% max | 0.8996 | 88.95% | 0.8029 |
| Kernel size | 5×5 | 0.7616 | 90.93% | 0.8377 |
| Channel width | 64 filters | 0.8743 | 88.91% | 0.7997 |
| Learning rate | 0.2 | 0.6461 | 93.43% | 0.8866 |

The 0.001 learning rate rose from 44.97% validation accuracy at epoch 10 to
85.69% at epoch 200. The 0.15 rate finished within 0.85 percentage points
of the best rate, 0.2, on average. The 16-filter model reached 88.99%
accuracy with about half the baseline's parameters.

For the official test, the lowest-loss validation checkpoint from seed 42
at learning rate 0.2 classified 11,629 of 12,630 images correctly (92.07%).
The release includes the [tested model weights](https://github.com/dsims4/csc671-classification/releases/download/200-epoch-suite/CSC671-Selected-Checkpoint.pt).

The published run reused some batch orders across seeds at different epochs.
New runs use independent shuffle streams. Use the tagged code to reproduce
the published batch orders.

Read the [report](report/report.md) or download the PDF, charts, and trial
data from the [200-epoch release](https://github.com/dsims4/csc671-classification/releases/tag/200-epoch-suite).

## See how a filter works

Set `TRIAL_DIR` to the path printed as `Trial data` by the comparison.

```bash
python -m pipeline.convolution_visualization "${TRIAL_DIR}/1-3-32-0.01/42/model.pt"
```

The figures show how one window of pixels and filter weights produces an
output, then show the full feature map before and after ReLU and pooling.
Find them in `artifacts/results/convolution/`.

## Individual runs

```bash
python main.py --baseline --epochs 10
```

This trains one baseline, picks its checkpoint by validation loss, and
scores it on the official test set. It writes `model.pt`, `training.json`,
`test.json`, and the baseline plots in `artifacts/results/`. Use
`python -m pipeline.testing CHECKPOINT` to test a selected sweep checkpoint.

Use `python main.py --epochs 1` for a quick training run with validation.
Add `--live-gradients` on a graphical Matplotlib backend to see the gradient
plot update during an individual run.
