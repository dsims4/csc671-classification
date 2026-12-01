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

Non-Compatible: Hardware such as macOS with intel chips are not compatible with newer torch models                                
Use `https://colab.research.google.com/drive/1SspAD3_3kgcBSRhKoVFy0t8CvKG9wIZo?usp=sharing`                                                                                                       |


| Hardware                  | Platform                                             | Install command |
|---------------------------|------------------------------------------------------| --- |
| Apple Silicon, MPS or CPU | macOS 14+                                            | `python -m pip install -r requirements-torch.txt` |
| CPU                       | Supported Linux or Windows                           | `python -m pip install -r requirements-torch.txt --index-url https://download.pytorch.org/whl/cpu` |
| NVIDIA GPU, CUDA 13.2     | Supported Linux or Windows, compatible GPU and driver | `python -m pip install -r requirements-torch.txt --index-url https://download.pytorch.org/whl/cu132` |
| AMD GPU, ROCm 7.14        | Supported Linux x86_64, compatible GPU and driver    | `python -m pip install -r requirements-torch.txt --index-url https://download.pytorch.org/whl/rocm7.14` |

These are available wheel combinations, not a guarantee that every GPU or operating system is supported. Check the [PyTorch installation guidance](https://pytorch.org/get-started/locally/) and [AMD compatibility matrix](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html) against the actual machine. CPU is the fallback on supported systems. Native Windows ROCm and Intel macOS are not covered by these pinned installation commands.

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

## Baseline run

After setup and download, run this from the repository root.

```bash
python main.py --suite --epochs 10
```

The suite trains the CNN, chooses the checkpoint with the lowest validation
loss, and scores it on the official test set. When it finishes, it replaces
its generated files in `artifacts/results/`.

| File | What it shows |
| --- | --- |
| `loss.png` | Training and validation loss by epoch, with the selected checkpoint marked |
| `accuracy.png` | Correct and incorrect predictions on the test set |
| `f1.png` | Test F1 for each sign class, with the macro average marked |

The checkpoint is `model.pt`. The raw metrics are in `training.json` and
`test.json`. Git ignores the dataset and generated outputs.

Watch for validation loss rising steadily while training loss keeps falling.
That pattern suggests the CNN is starting to overfit.

On macOS, use `MPLBACKEND=MacOSX python main.py --suite --epochs 10 --live-gradients`
to watch the gradient curve during training. To redraw plots for an existing
run, pass its directory to `python -m pipeline.visualization`.

## CNN sweeps

A sweep changes one setting at a time. To try pooling first or run all four
experiments, use the corresponding command.

```bash
python -m pipeline.sweeps --factor pooling
python -m pipeline.sweeps
```

| Factor | Settings tested | Baseline |
| --- | --- | --- |
| `pooling` | 0%, 25%, 50%, 75%, 100% max pooling in the first pooling layer | 100% max |
| `kernel` | 1×1, 3×3, 5×5, 7×7 for the first convolution | 3×3 |
| `width` | 16, 32, 48, 64 output channels for the second convolution | 32 |
| `learning-rate` | 0.001, 0.003, 0.01, 0.03, 0.1 for SGD | 0.01 |

For a 25% max pooling mix, each window outputs 25% of its maximum plus 75%
of its average. In all four sweeps, models use the same track split, 64 images
per batch, and 10 epochs. Within each of the three paired seeds, trials see
images in the same order. They also share the initial weights for layers with
matching shapes. Sharing the baseline gives 15 configurations and 45 runs.

Each finished sweep replaces `loss.png`, `accuracy.png`, `f1.png`, and
`metrics.json` in its folder under `artifacts/results/`. In each figure, a
faint dot shows one seed, the solid line shows the mean, and the dashed line shows
the baseline mean. Use mean validation loss at epoch 10 to compare settings.
The official test set is reserved for the selected configuration.

- **Loss** goes down as the model assigns more probability to the correct sign class.
- **Accuracy** is the fraction of images the model classified correctly.
- **Macro F1** averages the F1 scores across all 43 classes, giving each class
  equal weight. F1 balances precision and recall.

If a sweep is interrupted, use `--resume PATH` with its printed trial data
directory to reuse completed trials.

## Sweep results

These results average three seeds at epoch 10 on Apple Silicon using MPS.
Each row shows the tested setting with the lowest mean validation loss for
that sweep.

| Sweep | Best setting | Validation loss | Accuracy | Macro F1 |
| --- | --- | ---: | ---: | ---: |
| Baseline | Default settings | 0.6560 | 85.43% | 0.7696 |
| Pooling | 100% max | 0.6560 | 85.43% | 0.7696 |
| Kernel size | 5×5 | 0.5293 | 88.78% | 0.8043 |
| Channel width | 48 channels | 0.6354 | 85.52% | 0.7661 |
| Learning rate | 0.1 | 0.4541 | 91.98% | 0.8661 |

Learning rate gave the largest accuracy gain. Kernel size gave the largest
gain among the architecture choices. The 16-channel model reached 85.27%
accuracy with about half the baseline parameters and had the highest macro
F1 in the width sweep (0.7762).

## Baseline test result on CPU

The compact CNN trained on 31,349 images for 10 epochs on CPU. Epoch 10 had
the lowest validation loss (0.6589) and reached 86.15% accuracy on 7,860
validation images.

On the official test set, the model correctly classified 10,624 of 12,630
images (84.12% accuracy). Mean test loss was 0.7162 and macro F1 was 0.7638.
The most frequent error was reading a 70 km/h sign as 30 km/h (88 images).
