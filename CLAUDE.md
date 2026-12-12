# CLAUDE.md - Concrete Crack Segmentation

Guidance for Claude Code in this repo. All authored text is plain ASCII.

**Paths are always relative to the repository root.** Never hardcode an absolute path
in the notebook or in documentation.

## What this is

A complete, end-to-end semantic segmentation project, delivered as one rendered
Jupyter notebook: `crack_segmentation.ipynb` (exported as `crack_segmentation.html`).
The project is finished. Treat the notebook, its results and the committed caches as
final unless the user asks for a change.

```
RGB image patch  ->  segmentation model  ->  binary mask (0 = background, 1 = crack)
```

A crack-free patch has an empty target mask. There is **no** classification model and
no derived crack / no-crack label. Mask statistics are descriptive only, never model
inputs.

Research question: can we automatically localize cracks in concrete at pixel level?

## Repository layout

```
crack_segmentation.ipynb   the whole project; ALL code lives here (no src/ package)
crack_segmentation.html    rendered export of the notebook
requirements.txt           pinned dependencies
outputs/                   split.csv + cache files (patch table, weights, scores), committed
data/                      dataset, gitignored
```

## Dataset - verified facts, do not re-derive

Ozgenel, "Concrete Crack Segmentation Dataset", Mendeley V1, DOI
`10.17632/jwsn7tfbrp.1`, CC BY 4.0. Lives under `data/` with `rgb/` and `BW/`
subfolders. The notebook finds it by globbing for a directory containing both.

- 458 images, 458 masks, stems match exactly, zero orphans.
- `rgb/` mixes `.jpg` and `.JPG`; `BW/` is all `.jpg`. Pair by stem,
  case-insensitive on the extension.
- **EXIF orientation**: 179 files are Orientation=6, 15 are Orientation=3; masks
  carry no rotation. Dimensions match 279/458 before `exif_transpose`, 458/458
  after. The 15 Orientation=3 files match dimensions while upside-down, so shape
  equality is not proof of alignment. A content check (mean darkness inside the mask
  minus outside) scores 68.1 aligned vs 4.9 rotated, correct on 458/458.
- Masks open in RGB mode; convert to `L`. **Crack is white (255).** 1.104% of mask
  pixels are exactly 255 and 0.519% are 1-254 (JPEG ringing); binarize at 127.
- Crack ratio per image: mean 1.36%, median 1.17%, range 0.39-8.67%. No image has an
  empty mask; empty patches arise only from cropping.

**Getting the data on disk.** If `data/concreteCrackSegmentationDataset.rar` exists,
extract it (the archive root holds `BW/` and `rgb/`):

```bash
"/c/Program Files/7-Zip/7z.exe" x data/concreteCrackSegmentationDataset.rar -odata/concrete_crack_segmentation -aos
```

Verify that `rgb/` and `BW/` each hold 458 files. Beware the Mendeley "Download All"
zip: it wraps a truncated `.rar` (714,931,556 bytes, only 446 rgb images). The good
archive is 745,914,150 bytes.

## Methodology rules - breaking these invalidates the results

1. **Split source images, never patches**, and split on near-duplicate groups
   (phash, Hamming <= 8), because photos repeat the same wall. Assert the train/val/
   test id sets are disjoint.
2. **The split is frozen** in `outputs/split.csv` (all 458 images). Never recompute it.
3. **Always `ImageOps.exif_transpose` the RGB**, through the one loading helper.
4. **Masks are lossy JPEG** - the binarization threshold is a stated choice.
5. **Pixel accuracy is never the headline.** Predicting all background scores 98.6%.
   Report micro Dice and IoU; show macro Dice too and explain why it diverges.
6. **State the empty-mask convention** (Dice is 0/0 there).
7. **Train-only statistics.** Thresholds and hyperparameters come from train/val.
   Every number names its split. Validation scores are optimistic because the epoch
   and threshold were selected on validation.
8. **Never downscale whole images to patch size** - cracks are a few pixels wide.
9. **Deterministic val/test grids**: 256x256, stride 256, no augmentation.
10. **Val/test stay natural**; only training rebalances (50/50 crack/empty patches).

## Results (final)

Split 320 / 69 / 69 images. Train+val -> 63,330 patches (83.6% empty). Val grid
11,271 patches, test grid 11,100 patches.

| Method | Val Dice | Test Dice | Test IoU |
|---|---|---|---|
| Background | 0.000 | 0.000 | 0.000 |
| Otsu | 0.046 | 0.048 | 0.024 |
| Black-hat (CLAHE, k=101, thr=160) | 0.465 | 0.486 | 0.321 |
| Logistic Regression (7 features, 2 scales) | 0.615 | 0.660 | 0.493 |
| U-Net (4 levels, 482,737 params) | 0.882 | 0.870 | 0.770 |
| ResNet34 U-Net (24,436,241 params) | 0.898 | **0.886** | **0.795** |

- U-Net: base width 16, BCE + soft Dice, Adam 1e-3 with cosine annealing, AMP,
  batch 16, 20 epochs, best checkpoint by val Dice. Without the cosine schedule
  training was unstable.
- ResNet34 U-Net: torchvision `IMAGENET1K_V1` encoder, frozen for epochs 1-2, then
  fine-tuned at 1e-4 (decoder 1e-3).
- Logistic Regression at a val-tuned threshold of 0.85 reaches val Dice 0.741.
- Bootstrap on test (2,000 resamples of image groups): ResNet34 - U-Net +0.016
  (+0.009 to +0.023). One seed per network, so no training-variance estimate.
- Post-processing (closing + min-area) changes Dice by < 0.001.
- Main failure: faint hairline cracks.

**Do not shrink the U-Net.** Depth is the receptive field, and "spatial context is
what the deep model contributes" is the central claim.

## Environment

conda env `kaggle`, Python 3.14.6, torch 2.13.0+cu126, torchvision 0.28.0+cu126,
RTX 3060 Laptop (6 GB). Activate the env first, then call plain `python`. The bare
`python` on PATH outside the env is a different install without torch.

## Caching

`build_cache_path()` (setup cell) names each cache file in `outputs/` by a hash of the
parameters that shape it. Seven flags in the setup cell (`USE_CACHED_PATCH_TABLE`,
`LOAD_TRAINED_LOGISTIC_REGRESSION`, `USE_CACHED_BASELINE_SCORES`, `LOAD_TRAINED_UNET`,
`LOAD_TRAINED_PRETRAINED_UNET`, `USE_CACHED_POSTPROCESSING_SCORES`,
`USE_CACHED_TEST_SCORES`) load a cache when a matching file exists. Code is not in the
key: after editing a method, delete its cache file. Committed caches are whitelisted
by exact name in `.gitignore`; after a retrain, swap the old hash for the new one.
`PATCH_STAGE_SOURCE_IMAGE_COUNT` (`None` = all images) gives quick smoke runs.

## Notebook conventions

- Committed **with outputs**. Do not strip them. Re-export the HTML after a re-run.
- Every figure is followed by an interpretation; titles state the finding.
- Segmentation results render as image | ground truth | prediction | overlay.
- One `RANDOM_SEED` drives all randomness. Restart-and-Run-All must work.
- Label every table and figure with how many images produced it.

## Gotchas

1. **Import order in the setup cell is load-bearing.** Import numpy/pandas, then
   skimage/sklearn, then cv2/matplotlib, and **torch last**. Importing skimage after
   torch kills the kernel (`OMP: Error #15`, libiomp5md.dll). nbconvert reports only
   `DeadKernelError`. Do not add imports to later cells.
2. When editing the notebook JSON with a script, keep each `source` line's trailing
   newline and keep every cell's `id`, then run `nbformat.validate`.
3. To locate a crash, flatten the notebook to a script with a `print(">>> CELL n")`
   marker before each cell and run that instead.
