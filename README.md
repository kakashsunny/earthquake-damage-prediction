# 🏚️ Earthquake Damage Prediction: Which Buildings Fall First?

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)
![scikit_learn](https://img.shields.io/badge/scikit_learn-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-189FDD)
![LightGBM](https://img.shields.io/badge/LightGBM-2E8B57)
![Buildings](https://img.shields.io/badge/buildings_analysed-260%2C601-552583)

Predicting the damage grade (1 low, 2 medium, 3 almost destroyed) of **260,601 buildings** surveyed after the **2015 Gorkha earthquake in Nepal**, then turning the model into advice for seismologists and disaster planners: **where to act first, what to retrofit, and how to spend an inspection budget.**

> 🎯 **On 52,121 buildings the model never saw, it reaches 0.746 accuracy (baseline 0.569) and 0.691 macro-F1 (baseline 0.242). Ranking buildings by predicted risk and inspecting only the top 20 % finds 50 % of all almost-destroyed buildings, 2.5 times better than random inspection.**

![Hold-out comparison of all models](images/model_comparison.png)

## ✨ Highlights

* 🧪 **8 model families screened, 2 boosting libraries tuned** with `RandomizedSearchCV`, plus soft-voting ensembles, ordinal regression and class-weighting. The champion was chosen on a **separate validation set with a rule fixed in advance**; the test set was opened once
* 📏 **Every headline number has an interval:** bootstrap 95 % CIs, **paired bootstrap** tests between models, Wilson intervals on every rate chart, Bonferroni-corrected association tests
* 🔒 **Zero leakage by design:** hold-out created first, all preprocessing inside `Pipeline` / `ColumnTransformer`, stateless feature engineering, `building_id` dropped
* 🕵️ **Stress-tested three ways:** test rows without an identical training twin, random CV vs **leave-regions-out** CV with the champion itself, and per-region accuracy
* 🧾 **Self-auditing notebook:** conclusions are generated from executed results and an assertion cell checks that the champion, saved predictions and `results.json` all agree
* 🏗️ **From prediction to policy:** calibrated risk probabilities, a cost-sensitive decision rule, cumulative gains and 8 evidence-linked recommendations
* ✅ **Honest about limits:** the model does **not** transfer to unseen regions (accuracy 0.54), and the notebook says so on page one

## 📊 What the Data Says

### 0. The target and what predicts it

![Damage grade distribution](images/target_distribution.png)

Grades split 9.6 / 56.9 / 33.5 %. Always guessing grade 2 gives 0.569 accuracy but only 0.242 macro-F1, so both metrics are tracked.

![Association with damage grade (Cramér's V)](images/cramers_v.png)

![Categorical drivers](images/categorical_drivers.png)

### 1. Location decides more than anything else

![Damage grade by region and area](images/geography.png)

| Region (`geo_level_1_id`) | Buildings | Almost destroyed (grade 3) |
|:-|-:|-:|
| **17** | 21,813 | **80.8 %** |
| 18 | 3,189 | 73.1 % |
| 21 | 14,889 | 58.5 % |
| 8 | 19,080 | 52.0 % |
| 27 | 12,532 | 48.4 % |
| 26 | 22,615 | 8.6 % |
| 5 | 2,690 | 8.6 % |

Region ids alone explain 22 % of the variance of damage grade. The data has no shaking-intensity, soil or fault-distance column, so location almost certainly stands in for those hazards.

### 2. What a building is made of decides the rest

![Damage by construction material](images/materials.png)

| Building group | Share of stock | Almost destroyed |
|:-|-:|-:|
| Stone, mud or adobe only, **no cement or RC** | 83.0 % | **38.5 %** |
| Any cement or reinforced concrete | 13.0 % | **8.8 %** |
| Engineered reinforced concrete | 1.6 % | **1.8 %** |

Stone buildings: 47.3 % grade 3. Cement-mortar-brick: 5.6 %. The gap **persists inside every region** (for example region 17: mean grade 2.84 for weak-material buildings vs 2.06 with cement or RC), so it is not just geography.

![Same region, different materials](images/region_vs_material.png)

### 3. Size and age matter, but modestly

![Damage by floors, age, height and footprint](images/damage_by_numeric.png)

* **3-floor buildings are the worst** (44.2 % grade 3 vs 26.4 % for one floor)
* Damage rises with age: 23.5 % grade 3 for new buildings, about 38 to 39 % for 20 to 50 years
* Larger footprints do better (21.4 % above 15 vs 36 to 38 % for the smallest)
* Specific foundation, roof, ground-floor and other-floor types go with grade 3 below 6 %, but their codes are obfuscated, so engineers must decode them before they become building rules

### 4. The data fights back

| Data issue | Finding | Treatment |
|:-|:-|:-|
| **Label noise** | 11 % of buildings have an identical twin; **31 % of twin groups disagree on the grade** | Kept (real buildings), measured the effect on the test score |
| **Placeholder ages** | 1,390 buildings aged exactly 995, 106 aged exactly 200 | Converted to missing plus a flag, imputed inside the pipeline |
| **Huge geography** | 11,595 `geo_level_3` areas, 2,783 with fewer than 5 buildings | Numeric codes for trees, pooled one-hot for the linear model, no target encoding |
| **Rare class** | Grade 1 is only 9.6 % of data | Class weights compared instead of SMOTE, which would invent fractional binary buildings |

## 🤖 Modelling

Boosted trees win clearly. The top four models are statistically tied, so the champion was picked by a **rule fixed before the test set was opened**, not by the best test score.

| Model (hold-out, 52,121 buildings) | Accuracy = micro-F1 | Macro-F1 | QWK | Log-loss |
|:-|-:|-:|-:|-:|
| Always predict grade 2 | 0.569 | 0.242 | 0.000 | 15.54 |
| Logistic Regression | 0.718 | 0.647 | 0.565 | 0.619 |
| Random Forest | 0.727 | 0.660 | 0.573 | 0.619 |
| Ordinal regression (LightGBM + cut-points) | 0.732 | 0.673 | 0.594 | n/a |
| XGBoost (tuned) | 0.744 | 0.689 | 0.610 | 0.582 |
| LightGBM (tuned) | **0.748** | 0.695 | 0.617 | 0.570 |
| **Ensemble LightGBM + XGBoost** 🏆 | 0.746 | 0.691 | 0.613 | 0.574 |

### Champion: soft-voting ensemble of tuned LightGBM and XGBoost

| Metric | Test result | 95 % bootstrap CI |
|:-|-:|:-:|
| Accuracy (micro-F1) | **0.7460** | 0.7422 to 0.7498 |
| Macro-F1 | **0.6915** | 0.6862 to 0.6965 |
| Recall grade 1 / 2 / 3 | 0.512 / 0.857 / 0.625 | |
| PR-AUC (grade 3) | 0.794 | |
| ECE of P(grade 3), this test sample | 0.023 | |
| Brier (grade 3) | 0.133 vs 0.223 for a constant prior | |

**Why this one:** best validation score on 40,000 held-back training buildings, calibrated probabilities. Plain tuned LightGBM (0.7475) is statistically tied and simpler to serve, so it is an equally defensible production choice, and this is stated in the notebook rather than hidden.

**If missing a destroyed building is costlier than a false alarm**, use LightGBM with square-root class weights: accuracy 0.739, macro-F1 **0.708**, recall of grade 1 rises from 0.52 to **0.71** and of grade 3 from 0.63 to **0.69**.

### Screening and per-class errors

![Screening of 8 model families (5-fold CV)](images/model_screening.png)

![Confusion matrix and calibration of the champion](images/confusion_calibration.png)

Errors are mostly between neighbouring grades; only 1.1 % of errors confuse grade 1 with grade 3.

### What drives the predictions

![Permutation importance of the champion](images/permutation_importance.png)

Permutation importance is computed on the **actual champion**, not a proxy. Shuffling `geo_level_1_id` costs about 18 accuracy points, `geo_level_2_id` about 6, then material and age. An ablation confirms it: removing all geography costs **11 points** of cross-validated accuracy, while the hand-engineered features gave no measurable gain (reported as a negative result).

### Robustness checks

* **Duplicates:** accuracy on test buildings **without** an identical training twin is **0.743** vs 0.746 overall, so memorisation inflates the headline by only 0.3 points
* **Calibration:** top risk decile has 93.0 % observed grade 3, bottom decile 1.4 %
* **New regions:** random 5-fold CV gives **0.730**, but holding out whole regions gives **0.539**. The model has learned region-specific patterns, which is the most important limitation of the project

![Cumulative gains and calibration](images/gains_calibration.png)

## 🏗️ From Prediction to Strategy

| Inspect the top | Share of destroyed buildings found | Hit rate in the inspected group | Lift vs random |
|-:|-:|-:|-:|
| 5 % | 14.4 % | 96.1 % | 2.9x |
| 10 % | 27.8 % | 93.0 % | 2.8x |
| **20 %** | **50.2 %** | 83.9 % | **2.5x** |
| 30 % | 66.7 % | 74.4 % | 2.2x |
| 50 % | 86.1 % | 57.6 % | 1.7x |

![Highest-burden areas](images/hotspot_areas.png)

| # | Recommendation to seismologists and planners | Evidence |
|:-|:-|:-|
| 1 | Start mitigation in regions 17, 18, 21, 8 and 27, then the hotspot `geo_level_2` areas | Grade 3 share 48 to 81 %; some areas are 94 to 99 % |
| 2 | Make material the main retrofit and code lever | 38.5 % vs 8.8 % grade 3, same gap in every region |
| 3 | Decode and codify the protective foundation, roof and floor types | Grade 3 below 6 % for the best levels |
| 4 | Treat mid-rise unreinforced masonry as a risk group | 44.2 % grade 3 at 3 floors |
| 5 | Put older buildings first on inspection lists | 38 to 39 % at 20 to 50 years vs 23.5 % when new |
| 6 | Use calibrated probabilities to triage inspections | Top 20 % finds 50 % of destroyed buildings |
| 7 | Measure shaking, soil and fault distance before the next event | Location is the top predictor and the model fails on unseen regions |
| 8 | Do not treat any of this as causal | Associations from one earthquake |

*These are associations in observational data from a single earthquake, so engineers should test them before turning them into rules.*

## 🛠️ Workflow

1. **Data audit:** completeness, duplicates with conflicting labels, placeholder values, leakage and feature audit
2. **EDA:** target, numeric and categorical drivers with Wilson CIs, Cramér's V with Bonferroni correction, materials, geography, skewness and outlier table
3. **Features:** material counts, height per floor, age flags, all stateless
4. **Pipelines:** separate preparation for tree and linear models, fitted on training folds only
5. **Screen** 8 model families with 5-fold CV, **tune** LightGBM and XGBoost, build ensembles and an ordinal model
6. **Choose the champion** on a disjoint validation set with a rule fixed in advance
7. **Evaluate once** on the hold-out set with bootstrap CIs and paired model comparisons
8. **Stress-test:** twin-free subset, leave-regions-out CV, per-region accuracy, permutation importance, ablations
9. **Refit** on all data, save `holdout_predictions.csv`, `model_comparison_results.csv`, `results.json`, `requirements.txt`, and run the consistency audit

## 🚀 Quick Start

```bash
git clone https://github.com/kakashsunny/earthquake-damage-prediction.git
cd earthquake-damage-prediction
pip install -r requirements.txt
jupyter notebook
```

Download the project dataset (also the DrivenData competition *Richter's Predictor: Modeling Earthquake Damage*), place `train_values.csv` and `train_labels.csv` in a `Data/` folder next to the notebook, open `PRCP-1015-Earthquake-Damage-Prediction.ipynb` and run all cells (about 45 minutes). Set `FAST_RUN = True` in the setup cell for a 2-minute dry run.

## 📂 Repository

```
.
├── PRCP-1015-Earthquake-Damage-Prediction.ipynb   # executed, outputs saved
├── holdout_predictions.csv          # out-of-sample predictions and probabilities
├── model_comparison_results.csv     # all models, all metrics
├── results.json                     # machine-readable summary and fitted parameters
├── requirements.txt                 # pinned versions
└── images/                          # figures used in this README
```

## ⚠️ Limitations

* **Label noise** caps accuracy: identical buildings sometimes have different grades
* **Poor transfer to new regions** (0.54 accuracy when regions are held out). Use it for triage inside surveyed areas, not for a new earthquake in a new region without shaking and soil data
* No time variable exists, so leave-regions-out CV replaces a time-based split
* Category letters are obfuscated, so engineering interpretations are leads to test, not conclusions
* Calibration is reported on this test sample and may differ for another event

## 🔭 Next Steps

* Add measured shaking intensity, soil and distance-to-fault features and re-validate on unseen regions
* Decode the obfuscated categories with the survey owners
* Monitor accuracy, macro-F1 and calibration per region as new survey waves arrive
* Test spatial-aware and graph-based models

## 👤 Author

**K. Akash**, B.Tech in Computer Science and Engineering
[GitHub](https://github.com/kakashsunny)

⭐ **Found this useful? Give it a star.** Suggestions are welcome through issues.
