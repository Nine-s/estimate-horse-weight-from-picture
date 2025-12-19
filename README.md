# Horse Weight Estimation from Pictures (Sparse Landmark-Based Baseline)

**Abstract.**  
This project investigates whether a horse’s body weight can be estimated from images using pose landmarks alone. The study is intentionally constrained: data are sparse, uncalibrated, heterogeneous in viewpoint, and collected without a controlled measurement protocol. Using DeepLabCut keypoints, geometric feature engineering, and group-safe regression baselines, we show that some anatomical signal is present, but generalization across horses remains strongly limited by dataset size, scale ambiguity, and inter-horse variability.

Two clear outlier horses were removed from the dataset prior to modeling.

---

## Data and outputs

This repository contains:
- raw input images organized by horse
- a precomputed landmark dataset (`out/ml_landmarks_dataset_single.csv`)
- annotation overlays for visual quality control (`out/annotated_single/`)
- scripts for feature engineering and model training (`model_training/v2/`)

Large intermediate artifacts (e.g., videos generated for inference, DeepLabCut caches) are intentionally not versioned, as they can be regenerated from the provided data and scripts.

---

## Dataset description

### Source and nature of the data

The dataset was manually assembled for this repository from **publicly available images of famous racehorses**. All images were collected opportunistically from heterogeneous online sources (news articles, archives, fan websites, etc.), without any controlled acquisition protocol.

As a result:

- **Horse weights and heights are sparse and non-certified**
  - Values are taken from secondary sources (historical records, encyclopedic references, public databases).
  - They should be considered *approximate ground truth*, not precise measurements.
- **Image conditions are uncontrolled**
  - Viewpoints, poses, camera distances, focal lengths, and image resolutions vary widely.
  - No camera calibration or physical reference objects are available.

This dataset should therefore be understood as an **exploratory, proof-of-feasibility dataset**, not a benchmark-grade collection.

---

### Horses included and image counts

After preprocessing and quality filtering, the dataset contains the following **famous horses**, with the corresponding number of images per horse:

| Horse name | Images |
|-----------|--------|
| big_jake | 2 |
| black_caviar | 2 |
| brooklyn_supreme | 2 |
| duke_of_marmalade | 2 |
| horse_vincent | 1 |
| man_o_war | 2 |
| northern_dancer | 2 |
| ruffian | 2 |
| seattle_slew | 3 |
| secretariat | 3 |
| war_admiral | 2 |
| zenyatta | 2 |

Images placed under the `_not_selected/` directory are intentionally excluded and are not used in preprocessing or modeling.

---

### Excluded outliers

Two horses in the collection — **Big Jake** and **Brooklyn Supreme** — are historically among the **largest horses ever recorded** and lie far outside the typical size and weight range of the rest of the dataset.

Given the **very small sample size** and limited number of horses, these two individuals were excluded from the modeling experiments presented in this repository in order to:

- avoid extreme leverage effects in regression,
- prevent unstable splits in group-based evaluation,
- focus the analysis on the more common racehorse morphology range.

Importantly, this exclusion is **not principled or permanent**. Re-including these extreme cases would be both appropriate and scientifically interesting once more data becomes available, particularly to study how well landmark-based geometry extrapolates to rare morphologies.

---

## Results summary (best observed configuration)

The following results were obtained after removing two clear outlier horses and evaluating all models using **group-safe protocols** (a horse is never shared between train and test).

**Dataset characteristics:**
- 21 samples (images)
- 10 unique horses (groups)
- 22 engineered feature columns after cleaning

### Best overall model: Ridge regression (linear baseline)

Among all tested models, **Ridge regression** provided the most **stable and interpretable performance** under group-safe evaluation.

Key results for Ridge:

- **GroupKFold (5-fold, group-safe) — per-horse**
  - MAE ≈ **45.0**
  - RMSE ≈ **61.7**

- **Repeated group hold-out (20 random splits) — per-horse**
  - MAE mean ≈ **46.6**
  - MAE std ≈ **29.0**

This makes Ridge the strongest baseline in terms of:
- lowest average error under robust evaluation,
- lower variance than tree-based models,
- absence of strong overfitting signals.

### Leave-one-horse-out behavior (fold-level analysis)

Inspecting GroupKFold fold-by-fold results shows strong **horse-dependent variability**:

- **Best-performing held-out pairs**
  - `man_o_war / war_admiral`: MAE ≈ **11.3**
  - `zenyatta / northern_dancer`: MAE ≈ **14.8**

- **Hardest held-out pairs**
  - `duke_of_marmalade / ruffian`: MAE ≈ **74.7**
  - `secretariat / black_caviar`: MAE ≈ **66.9**

This indicates that generalization difficulty is not uniform across horses and is likely influenced by morphology, pose distribution, and scale ambiguity.

### Why more complex models did not win

- **ElasticNet** behaved similarly to Ridge but with slightly higher variance.
- **Random Forest** and **Gradient Boosting** occasionally achieved low error on individual splits, but:
  - performed worse in GroupKFold out-of-fold metrics,
  - showed much higher instability across repeated splits,
  - exhibited clear overfitting in this small-sample regime.

As a result, their occasional strong test performance should be interpreted as **split-dependent luck**, not reliable generalization.

---

---

## Results summary (leave-one-horse-out evaluation)

All reported results below are produced with **strict group separation** (a horse is never seen in both train and test) and focus on **leave-one-horse-out (LOHO)** generalization.

**Run configuration**
```bash
python train_v2.py --csv training_data.csv --outdir model_out_loho --kfolds 10 --repeats 0 --test_groups 0.1
```

**Dataset characteristics (modeling subset)**
- 21 samples (images)
- 10 unique horses (groups)
- 22 engineered feature columns after cleaning

### What “leave-one-horse-out” means here

With 10 horses and `--kfolds 10`, cross-validation becomes LOHO:

- **10 folds total**
- each fold trains on **9 horses**
- tests on **1 unseen horse**

The headline metrics come from: **`GROUPKFOLD10 OOF metrics`**, which aggregate predictions across all 10 held-out-horse folds.

> Note: some horses have only 1 image, so fold-level R² is often undefined. For this reason, MAE/RMSE are the primary metrics.

### Best-performing baseline: Ridge regression

**Ridge (GroupKFold10 OOF, per-horse):**
- MAE ≈ **43.9 kg**
- RMSE ≈ **60.0 kg**

In conclusion:
- when predicting the weight of a **completely unseen horse**, the model is off by **~44 kg on average** (after averaging predictions per horse);
- the higher RMSE indicates that **a few horses incur very large errors**, not just small consistent drift.


## Conclusion

This work demonstrates that estimating horse weight from images using pose landmarks alone is **feasible but fundamentally limited** under sparse, uncalibrated conditions.

With only 10 horses, simple linear models (Ridge regression) outperform more complex alternatives by virtue of stability rather than expressive power. The dominant sources of error are not modeling choices, but dataset constraints: limited numbers of distinct horses, lack of absolute scale information, pose and viewpoint variability, and noisy ground-truth labels.

These results should therefore be interpreted as a **baseline feasibility study**, not a production-ready solution.