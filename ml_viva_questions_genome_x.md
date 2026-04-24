# Genome-X ML Viva Notes

## 1. One-Line Project Summary

Genome-X is a CRISPR guide ranking pipeline that scans FASTA DNA input, extracts SpCas9-compatible guide RNAs, converts each guide into engineered biological features, predicts editing efficiency with a supervised regression model, and exports ranked candidates for downstream validation.

## 2. What Changed In The Current ML Version

- The old version used a very small feature set and always trained an XGBoost regressor.
- The current version uses richer sequence features and compares multiple models before choosing the best one.
- The current training pipeline benchmarks `gradient_boosting`, `xgboost`, and `random_forest`.
- The current saved artifact filename is still `genome_x_xgboost.model`, but the actual model stored inside can be a different model.
- In the latest run, the selected model is `gradient_boosting`, not XGBoost.

## 3. Core Viva Question: What Are The Features Used?

The current feature engineering is implemented in `model/feature_engineering.py`.

The model now uses **125 total features** per 20-nt guide sequence.

### Feature groups

- 17 high-level biological and statistical features
- 8 base composition features
- 4 local window GC features
- 16 dinucleotide frequency features
- 80 positional one-hot nucleotide features

### Exact total

- High-level features = 17
- Base counts and fractions = 8
- Window GC features = 4
- Dinucleotide features = 16
- Positional one-hot features = 20 positions x 4 bases = 80
- Total = 17 + 8 + 4 + 16 + 80 = **125**

## 4. High-Level Features Used

These are the 17 broad engineered features:

- `GC_Content`
- `AT_Content`
- `Seed_GC_Content`
- `Distal_GC_Content`
- `Molecular_Weight`
- `Shannon_Entropy`
- `Longest_Homopolymer`
- `Contains_TTTT`
- `Contains_GGGG`
- `Starts_With_G`
- `Starts_With_A`
- `Ends_With_G`
- `Ends_With_C`
- `GC_Skew`
- `AT_Skew`
- `Purine_Fraction`
- `Pyrimidine_Fraction`

### Why these matter biologically

- `GC_Content` and `Seed_GC_Content` capture thermodynamic stability.
- `Longest_Homopolymer` penalizes repetitive stretches that often reduce guide quality.
- `Contains_TTTT` is important because long T runs can create undesirable behavior.
- `Shannon_Entropy` measures sequence complexity.
- Start and end indicators capture position-specific bias.
- `GC_Skew` and `AT_Skew` capture imbalance in composition.

## 5. Composition Features

These are 8 more features:

- `A_Count`
- `C_Count`
- `G_Count`
- `T_Count`
- `A_Fraction`
- `C_Fraction`
- `G_Fraction`
- `T_Fraction`

These tell the model how the whole guide is composed, beyond just GC percentage.

## 6. Window And Dinucleotide Features

### Window GC features

The 20-nt guide is split into four 5-nt windows:

- `Window_1_GC`
- `Window_2_GC`
- `Window_3_GC`
- `Window_4_GC`

This helps the model see whether GC is balanced across the guide or concentrated in only one region.

### Dinucleotide features

The model also uses 16 dinucleotide frequency features:

- `Dinuc_AA`
- `Dinuc_AC`
- `Dinuc_AG`
- `Dinuc_AT`
- `Dinuc_CA`
- `Dinuc_CC`
- `Dinuc_CG`
- `Dinuc_CT`
- `Dinuc_GA`
- `Dinuc_GC`
- `Dinuc_GG`
- `Dinuc_GT`
- `Dinuc_TA`
- `Dinuc_TC`
- `Dinuc_TG`
- `Dinuc_TT`

These help capture short-range sequence patterns that simple GC alone cannot represent.

## 7. Positional Features

The model uses one-hot encoding for each nucleotide at each of the 20 positions.

Examples:

- `Pos_01_A`
- `Pos_01_C`
- `Pos_01_G`
- `Pos_01_T`
- `Pos_20_A`
- `Pos_20_C`
- `Pos_20_G`
- `Pos_20_T`

This adds 80 features total.

### Why positional one-hot is better than the old numeric encoding

The older approach mapped `A=1, T=2, G=3, C=4`, but that falsely implies an order between bases. One-hot encoding is better because it treats nucleotides as categories, not magnitudes.

## 8. Important Viva Question: Why Is Model Choice Based On Features?

Model selection depends on the nature of the features.

### If features are very few and simple

- A lighter model like linear regression can sometimes be enough.
- This was a fair criticism of the older version.

### In the current version

- The feature set is now much richer and more non-linear.
- There are continuous features, binary features, sparse one-hot features, motif indicators, and interaction-like patterns.
- Relationships such as "middle GC is good, too low is bad, too high is bad" are non-linear.
- Homopolymer penalties and motif effects are threshold-based, which tree models handle well.

That is why tree ensembles are now a reasonable family of models for this project.

## 9. Which Models Were Compared?

The current training pipeline compares these three models:

- `GradientBoostingRegressor`
- `XGBRegressor`
- `RandomForestRegressor`

This comparison is implemented in `model/train_model.py`.

## 10. How Does The Project Select The Right Model?

The selection logic is:

1. Load or generate the training data.
2. Convert sequences into the 125-feature table.
3. Split the data into train and test sets.
4. Perform 5-fold cross-validation on the training portion.
5. Compare models using cross-validation metrics.
6. Choose the model with the best generalization performance.
7. Retrain the selected model on the training split.
8. Evaluate on the held-out test split.

### Metrics used for model selection

- `MAE`
- `R2`

Lower `MAE` is better. Higher `R2` is better.

### Why cross-validation is useful

Cross-validation reduces the risk of trusting one lucky split. It checks whether a model performs consistently across multiple folds.

## 11. Which Model Is Used Currently?

In the latest run, the selected model is:

- **`GradientBoostingRegressor`**

This result comes from `model/training_metrics.json`.

Even though the model file is named `genome_x_xgboost.model`, the actual trained object inside the bundle is currently gradient boosting.

## 12. Current Model Comparison

Latest cross-validation comparison:

- `gradient_boosting`
  - CV MAE = `0.01978`
  - CV R2 = `0.94993`
- `xgboost`
  - CV MAE = `0.02040`
  - CV R2 = `0.94353`
- `random_forest`
  - CV MAE = `0.02603`
  - CV R2 = `0.89706`

### Interpretation

- Gradient boosting performed best overall.
- XGBoost was close, but slightly worse in both MAE and R2.
- Random forest was clearly weaker on this feature set and label generation scheme.

So the current answer is:

**XGBoost was not selected just because it is popular. The code actually compared models, and gradient boosting won.**

## 13. Why Did Gradient Boosting Win Here?

Possible reasons:

- The current training labels are synthetic and generated from relatively smooth hidden rules.
- Gradient boosting works very well on structured tabular data with moderate non-linearity.
- It can model threshold behavior without needing very deep trees.
- On this dataset, it generalized slightly better than XGBoost.

### Honest viva answer

The project does not assume one model is always best. It benchmarks multiple models and keeps whichever performs best on the current feature space and evaluation setup.

## 14. Train-Test Split: 70:30 Or 80:20?

The current default split is:

- **70:30**

The code also benchmarks 80:20 and 70:30.

### Current benchmark

- `80:20`
  - MAE = `0.01904`
  - RMSE = `0.02292`
  - R2 = `0.95521`
  - Pearson = `0.97770`

- `70:30`
  - MAE = `0.01905`
  - RMSE = `0.02284`
  - R2 = `0.95585`
  - Pearson = `0.97808`

### Viva explanation

Both splits are very close. The 70:30 split gives a slightly larger test set and still preserves strong performance, so it is a reasonable default for more reliable evaluation.

## 15. What Are The Most Important Features Right Now?

Top learned features from `model/feature_importance.csv`:

- `Longest_Homopolymer`
- `AT_Content`
- `Seed_GC_Content`
- `GC_Content`
- `Contains_TTTT`
- `Shannon_Entropy`
- `Window_1_GC`
- `Starts_With_G`
- `Pos_01_G`

### What this means

The model is not relying only on one simple metric. It is learning from stability, repetition, complexity, local GC balance, and position-specific nucleotide signals.

## 16. Important Formulas

### GC content

`GC_Content = ((count(G) + count(C)) / length(seq)) * 100`

### Molecular weight

`Molecular_Weight = sum(weight(base) for each base in the sequence)`

### Shannon entropy

`Entropy = -sum(p_i * log2(p_i))`

This measures sequence diversity.

### Mean Absolute Error

`MAE = (1/n) * sum(|y_true - y_pred|)`

### R-squared

`R2 = 1 - (SS_res / SS_tot)`

## 17. What Does The Training Script Actually Do?

File: `model/train_model.py`

Main responsibilities:

- generate or load training data
- build 125 engineered features
- benchmark multiple models
- compare 70:30 and 80:20 split behavior
- save metrics JSON
- save split benchmark CSV
- save feature importance CSV
- save the best model bundle

### Important output files

- `model/genome_x_xgboost.model`
- `model/training_metrics.json`
- `model/split_benchmark.csv`
- `model/feature_importance.csv`

## 18. What Does The Prediction Script Do?

File: `model/predict_guides.py`

Main responsibilities:

- read FASTA input
- scan both forward and reverse strands
- find 20-nt guides followed by NGG PAM
- build the same 125 features
- apply the trained model
- compute specificity proxy and composite score
- penalize repetitive multi-hit guides
- export full and filtered ranked guide lists

### Output files

- `model/predicted_efficiency.csv`
- `model/final_filtered_gRNAs.csv`
- `model/prediction_summary.json`

## 19. Current FASTA Prediction Result On This Project Input

Latest run on `model/input.fasta`:

- records scanned = `2`
- candidate guides found = `29,985`
- qualified guides exported = `25`
- top predicted efficiency = `0.9178`
- mean predicted efficiency = `0.6935`

## 20. Strong Viva Answer: Why Not Only Use XGBoost?

Use this answer:

In the old version, that criticism would be correct because the feature set was too small. In the improved version, the feature space is much richer, with 125 sequence-derived features. Even then, the project does not force XGBoost. It benchmarks gradient boosting, XGBoost, and random forest using cross-validation and holdout evaluation. In the current run, gradient boosting performed best, so that is the model currently being used.

## 21. Strong Viva Answer: Why Not Use A Very Light Model Only?

Use this answer:

A very light model can work when the feature space is small and relationships are simple. But here the feature space includes binary motifs, non-linear GC effects, sparse positional one-hot encoding, and interaction-like sequence patterns. Tree-based boosting models can capture those patterns better without requiring heavy manual interaction terms.

## 22. Honest Limitations To Say In Viva

- The current training source is still synthetic, not a large real wet-lab benchmark dataset.
- Because of that, the evaluation numbers are engineering-valid but not biological proof.
- Specificity is still a proxy score, not a full genome-wide off-target model.
- The file name still says `xgboost`, but the selected model can be different.
- The real scientific next step is training on experimental guide-efficiency data.

## 23. Best Final Summary For Viva

Genome-X is a guide RNA ranking pipeline, not just a web app. The real ML contribution is that each candidate guide is represented by 125 engineered biological and positional features, then multiple regression models are benchmarked using cross-validation and holdout testing. In the current pipeline, gradient boosting outperformed XGBoost and random forest, so it became the selected model. The system then uses that trained model to score guides from FASTA input, rank them, penalize repetitive candidates, and export the best shortlist for downstream CRISPR validation.
