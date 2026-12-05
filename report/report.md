# European Traffic Sign Classification Using CNNs

Duncan Sims, Chadd Holman, and Aljhay Jhaslie Garcia Soriano

Team 5, CSC 671/871 Deep Learning, Fall 2026

## Abstract

We built a convolutional neural network (CNN) to classify 43 kinds of traffic signs and tested which changes helped when we varied one setting at a time. We compared pooling, first-layer kernel size, second-layer width, and learning rate across 126 trials. After the 10-epoch comparison, the instructor noted that the lower learning rates had room to improve. We reran the trials for 200 epochs each. The 0.001 rate improved from 44.97% to 85.69% validation accuracy. The 0.2 rate still led with 93.43%. The selected checkpoint reached 92.07% accuracy on 12,630 official test images.

## 1 Introduction

The task is to predict the class of a cropped traffic sign photo. We wanted to find out which changes helped a small CNN recognize unseen signs while keeping the model compact. We changed one setting at a time against a shared two-layer baseline. The 10-epoch comparison in the presentation gave every setting the same short training budget. The follow-up asked whether the slower learning rates could close the gap with more time to learn.

## 2 Preliminaries

We ran the comparison on an AMD Radeon RX 9070 under WSL2 with Python 3.14.10 and PyTorch 2.14.1 with ROCm 7.2. We used PyTorch for the model and training and Matplotlib for the figures.

### 2.1 Data Preparation

We used the [German Traffic Sign Recognition Benchmark][dataset]. We split its 39,209 training photos into 31,349 training and 7,860 validation images. Several frames often show the same physical sign, so we kept each group of related frames in one split. We used a stratified group split with seed 42. The 12,630 official test photos were set aside for final evaluation.

We resized each photo to 32 × 32 RGB pixels, divided the pixel values by 255, and normalized each color channel using its training mean and standard deviation. We reused those statistics on the validation images.

### 2.2 CNN Implementation

The baseline uses two convolutional layers with 16 and 32 filters. Both use 3 × 3 kernels, followed by ReLU and 2 × 2 max pooling. The two pooling layers reduce the grid from 32 × 32 to 8 × 8. A fully connected layer maps the flattened features to 43 class scores. The model has 93,195 trainable parameters.

![Four panels showing a stop sign and the feature map after convolution, ReLU, and pooling.](feature-maps.png)

**Figure 1.** Output of one first-layer filter on a validation image. ReLU sets negative responses to zero, and max pooling keeps the largest value in each 2 × 2 window.

### 2.3 Training and Evaluation

We trained with stochastic gradient descent, cross-entropy loss, and batches of 64 images. The baseline learning rate was 0.01. The sweeps covered 13 pooling mixes, 10 first-layer kernel sizes, 10 second-layer widths, and 12 learning rates from 0.001 to 0.2. Sharing the baseline gave 42 unique settings. With seeds 42, 142, and 242, we ran 126 trials and recorded 25,200 epochs.

Runs with the same seed saw batches in the same order and shared the starting weights of layers with matching shapes. We recorded validation loss, accuracy, and macro F1 after each epoch. Macro F1 gives each class equal weight. Each run saved the checkpoint with the lowest validation loss. Table 1 uses epoch 200 for every setting. The official test uses a saved checkpoint from the setting with the lowest mean validation loss at epoch 200.

### 2.4 Reproducing the Comparison

Use the `200-epoch-suite` tag and the [recorded WSL2 setup][setup] to reproduce the published comparison. From the repository root, run `python -m pipeline.data_ingestion` to download the data, then run `main.py` with the documented ROCm launcher. The [comparison archive][archive] includes all 12 plots and per-seed histories. Run `python -m pipeline.testing CHECKPOINT` with the path to the [released checkpoint][checkpoint] to verify the official test directly. The setup guide includes the complete commands and dataset checks.

## 3 Results

| Sweep | Lowest-loss setting | Validation loss | Accuracy | Macro F1 |
| --- | --- | ---: | ---: | ---: |
| Baseline | Default settings | 0.8996 | 88.95% | 0.8029 |
| Pooling | 100% max pooling | 0.8996 | 88.95% | 0.8029 |
| Kernel size | 5 × 5 | 0.7616 | 90.93% | 0.8377 |
| Width | 64 second-layer filters | 0.8743 | 88.91% | 0.7997 |
| Learning rate | 0.2 | 0.6461 | 93.43% | 0.8866 |

**Table 1.** Mean validation results over three seeds at epoch 200. Each sweep row shows the setting with the lowest mean validation loss in that sweep.

At epoch 200, changing the learning rate gave the largest accuracy gain over the shared baseline. The 5 × 5 first-layer kernel reached 90.93%. A second layer with 16 filters reached 88.99% accuracy with 46,843 parameters, almost half the baseline count. The 64-filter model had the lowest loss in the width sweep.

![Two line plots showing validation accuracy and cross-entropy from epoch 1 to epoch 200 for four learning rates.](learning-rate-by-epoch.png)

**Figure 2.** Validation accuracy and cross-entropy over 200 epochs for four of the 12 learning rates. Lines show three-seed means, shaded bands show the range across seeds, and the dashed line marks epoch 10.

### 3.1 Official Test and Common Errors

The 0.2 learning rate gave the lowest mean validation loss at epoch 200. We used seed 42 for the official test. Its lowest-validation-loss checkpoint was at epoch 5. It correctly classified 11,629 of the 12,630 official test images, for 92.07% accuracy, 0.8710 macro F1, and 0.4283 mean test loss.

The confusion matrix showed two frequent speed-limit errors. The model read 59 of the 450 signs marked 100 km/h as 120 km/h, and 36 of the 450 signs marked 60 km/h as 80 km/h. It also read 29 of the 150 slippery-road signs as left-curve warnings. These counts show which pairs contributed most to the test errors.

## 4 Analysis

### 4.1 Instructor Feedback

The instructor pointed out that 10 epochs left room for improvement at the lower learning rates. A smaller learning rate makes smaller updates, so a model can take more passes through the data to reach a given accuracy. We kept the settings and seeds fixed and increased the training budget to 200 epochs per trial to see how much of the gap would close.

At 0.001, validation accuracy rose from 44.97% at epoch 10 to 85.69% at epoch 200. Its gap from 0.2 narrowed from 48.85 to 7.74 percentage points. At 0.005, accuracy increased from 79.82% to 88.08%, and the gap narrowed from 14.01 to 5.35 points. Figure 2 shows that the smallest rates took much longer to approach their later performance.

### 4.2 What Changed with More Training

The 0.15 rate finished 0.85 percentage points behind 0.2 on average. Its gaps across the three matched seeds ranged from 0.36 to 1.16 points. The smallest rates still lagged by several points. At 0.2, mean validation loss rose from 0.4010 at epoch 10 to 0.6461 at epoch 200, while average accuracy stayed close to 94%. Checkpointing retained the weights from the epoch with the lowest validation loss while training continued.

The published run generated batch orders from the training seed plus the epoch index. Adjacent seeds shared 100 batch orders at different epochs. Orders were paired within each seed, and the overlap reduced shuffle variation across seeds. The current runner uses separate seed and epoch inputs for future comparisons.

## 5 Conclusion

More training narrowed the gap substantially for the smallest learning rates, and 0.2 remained the strongest setting tested. The 5 × 5 kernel improved validation accuracy, and the 16-filter model retained roughly the baseline accuracy with about half as many parameters. The selected checkpoint reached 92.07% on the official test. Each result measures a single change against the baseline. The presentation’s proposed follow-up would test the larger kernel and higher learning rate together.

## Use of Generative AI

OpenAI Codex acted as a training watchdog. It recorded progress, checked saved checkpoints, and restarted the interrupted run using 122 completed trials. The runner saved weights when validation loss improved. Codex identified common misclassifications from the held-out confusion matrix and helped draft the report and plot the results.

## References

[German Traffic Sign Recognition Benchmark][dataset]

[Project code for the published experiment][repository]

[dataset]: https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign
[repository]: https://github.com/dsims4/csc671-classification/tree/200-epoch-suite
[archive]: https://github.com/dsims4/csc671-classification/releases/tag/200-epoch-suite
[setup]: https://github.com/dsims4/csc671-classification/blob/main/report/reproduce-rocm-wsl.md
[checkpoint]: https://github.com/dsims4/csc671-classification/releases/download/200-epoch-suite/CSC671-Selected-Checkpoint.pt
