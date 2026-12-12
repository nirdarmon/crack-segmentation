# Concrete Crack Segmentation with Deep Learning

Pixel-level localization of cracks in concrete surfaces, built end to end in one
Jupyter notebook: data quality control, a leakage-safe split, exploratory analysis,
classical and learned baselines, two U-Nets, error analysis, explainability, and a
single evaluation on a held-out test split.

**Read the report:** [`crack_segmentation.ipynb`](crack_segmentation.ipynb), or
download [`crack_segmentation.html`](crack_segmentation.html) and open it in a browser.
The notebook is committed with all outputs and figures. It is large, so GitHub's
preview may fail to load it. The HTML always works.

```
RGB image patch (256 x 256)  ->  segmentation model  ->  binary mask (0 = background, 1 = crack)
```

<p align="center">
  <img src="images/best_predictions.png" width="650" alt="Image, ground truth, U-Net prediction and overlay for five validation patches">
</p>

*U-Net predictions on validation patches: image, human annotation, prediction, and
overlay (green = annotation, red = prediction, overlap looks orange).*

## Results

Held-out test split: 69 source images, 11,100 patches at native resolution. All
settings (epoch, threshold) were selected on validation and frozen before testing.
Scores are micro Dice / IoU over all test pixels.

| Method | Test Dice | Test IoU |
|---|---|---|
| Predict all background | 0.000 | 0.000 |
| Otsu threshold | 0.048 | 0.024 |
| Morphological black-hat + threshold | 0.486 | 0.321 |
| Per-pixel Logistic Regression on a filter bank | 0.660 | 0.493 |
| U-Net from scratch (483k parameters) | 0.870 | 0.770 |
| **U-Net with ImageNet-pretrained ResNet34 encoder** (24.4M parameters) | **0.886** | **0.795** |

A bootstrap over test images (2,000 resamples) puts the pretrained model's gain over
the plain U-Net at +0.016 Dice (95% interval +0.009 to +0.023).

<p align="center">
  <img src="images/model_comparison.png" width="600" alt="Validation micro Dice per method">
</p>

The "predict all background" row scores **98.6% pixel accuracy**. That is why the
project reports Dice and IoU and never uses accuracy as the main metric.

## Main findings

- **Data quality decides whether the labels line up.** 194 photos carry an EXIF
  rotation that their masks lack. 15 of them are upside-down while their dimensions
  still match, so only a content-based check (darkness inside vs. outside the mask)
  proves alignment. The JPEG masks also have one ambiguous gray pixel for every two
  crack pixels, so the binarization threshold has to be chosen deliberately.
- **Extreme class imbalance shapes every choice.** About 98.6% of pixels and 83% of
  patches are background. Training is rebalanced to 50/50 crack and empty patches.
  Validation and test grids stay complete and unsampled.
- **Spatial context is what the deep model adds.** Logistic Regression finds as many
  crack pixels as the U-Net but produces several times more false alarms. Even with
  a tuned threshold it reaches only 0.741 validation Dice, against the U-Net's 0.882.
  The figure below shows the same patches through every model. The top three rows
  show the largest U-Net advantage, and the bottom two show its typical failure on
  faint hairlines.
- **Pretraining helps a little, and only after fine-tuning.** With the encoder
  frozen, the pretrained model scores below the plain U-Net. After the encoder is
  unfrozen it leads at every epoch.
- **The common failure is faint hairline cracks.** Both U-Nets miss some
  low-contrast cracks completely. Post-processing (closing, small-component removal)
  changes Dice by less than 0.001.
- **Explainability:** permutation importance shows that Logistic Regression relies
  on large-scale gradient and darkness. Occlusion sensitivity shows that the U-Net's
  evidence lies on the crack itself, not on lighting or borders.

<p align="center">
  <img src="images/same_patch_every_model.png" width="800" alt="The same validation patches segmented by Black-hat, Logistic Regression, U-Net and ResNet34 U-Net, with per-patch Dice">
</p>

<p align="center">
  <img src="images/occlusion.png" width="800" alt="Occlusion sensitivity maps for a U-Net success and a U-Net failure">
</p>

*Occlusion sensitivity: how much the U-Net's crack prediction drops when each 32x32
region is hidden. In the success case, the evidence sits on the crack edge.*

## Methodology highlights

- **Leakage-safe split.** The 458 source photos are grouped by perceptual hash
  (near-duplicates of the same wall) and split 70/15/15 by group *before* cropping.
  The split is frozen in [`outputs/split.csv`](outputs/split.csv).
- **Native resolution.** Images are cut into 256 x 256 patches without downscaling,
  because cracks are only a few pixels wide. Patches are cropped lazily from a
  metadata table and never written to disk.
- **Deterministic evaluation.** Validation and test use a fixed, non-overlapping
  grid with no augmentation.
- **Honest reporting.** Micro and macro Dice are both reported, and the notebook
  explains why they diverge. It also states that the validation scores are
  optimistic, because the epoch and threshold were selected on validation.

## Notebook outline

1. Problem and goal, 2. Motivation, 3. Data, 4. Setup, 5. What is one data point,
6. Cleaning and quality control, 7. Group-based split, 8. Patch creation,
9. EDA (PCA, t-SNE, K-Means), 10. Segmentation metrics, 11. Models (classical
baselines, Logistic Regression, U-Net, ResNet34 U-Net, comparison, post-processing),
12. Confusion matrices and error analysis, 13. Explainability, 14. Held-out test
evaluation with bootstrap intervals, 15. Tools, 16. Limitations, 17. Conclusions.

## Dataset

Ozgenel, C.F., "Concrete Crack Segmentation Dataset", Mendeley Data, V1 (2019).
DOI: [10.17632/jwsn7tfbrp.1](https://doi.org/10.17632/jwsn7tfbrp.1), CC BY 4.0.

458 high-resolution photos (mostly 4032 x 3024) of concrete surfaces, with manually
annotated binary crack masks (white = crack). The dataset is not included in this
repo. Download it from the DOI and extract it anywhere under `data/`. The notebook
finds it by searching for a folder that contains both `rgb/` and `BW/`.

## Running it

Developed with Python 3.14 and PyTorch 2.13 (CUDA 12.6) on an NVIDIA RTX 3060 Laptop
GPU (6 GB).

```bash
pip install -r requirements.txt
jupyter lab crack_segmentation.ipynb
```

Then run Kernel > Restart and Run All. All randomness is seeded (`RANDOM_SEED = 42`).

The trained weights, the patch table and all scores are cached in `outputs/` and
committed. With the cache flags in the notebook's setup cell left at `True`, a full
run takes minutes instead of about three hours of training. Set a flag to `False` to
recompute that step. For a quick smoke run, set `PATCH_STAGE_SOURCE_IMAGE_COUNT` to a
small number (e.g. 6) and `NUMBER_OF_TRAINING_EPOCHS` to 3.

## Repository layout

```
crack_segmentation.ipynb    the full project, committed with outputs
crack_segmentation.html     rendered export of the notebook
requirements.txt            pinned dependencies
outputs/                    frozen split, patch table, model weights, cached scores
data/                       dataset (not committed)
images/                     figures used in this README, exported from the notebook
CLAUDE.md                   project conventions and methodology rules
```
