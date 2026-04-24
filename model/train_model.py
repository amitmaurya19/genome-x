import argparse
import json
import random
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split

import config
import feature_engineering as fe


def set_global_seed(seed):
    random.seed(seed)
    np.random.seed(seed)


def hidden_efficiency_rule(seq, rng):
    gc = fe.calculate_gc(seq)
    seed_gc = fe.calculate_gc(seq[10:])
    entropy = fe.shannon_entropy(seq)
    longest_run = fe.longest_homopolymer(seq)

    gc_term = max(0.0, 1 - abs(gc - 50) / 50) * 0.26
    seed_term = max(0.0, 1 - abs(seed_gc - 55) / 55) * 0.18
    entropy_term = (entropy / 2.0) * 0.12
    start_term = 0.06 if seq[0] == "G" else 0.0
    end_term = 0.04 if seq[-1] in {"G", "C"} else 0.0
    balanced_windows = sum(fe.calculate_gc(seq[i:i + 5]) >= 40 for i in range(0, len(seq), 5))
    window_term = (balanced_windows / 4.0) * 0.07

    penalties = 0.0
    penalties += min(0.18, max(0, longest_run - 3) * 0.06)
    penalties += 0.12 if "TTTT" in seq else 0.0
    penalties += 0.07 if fe.calculate_gc(seq[:5]) < 20 or fe.calculate_gc(seq[:5]) > 80 else 0.0
    penalties += 0.05 if fe.gc_skew(seq) > 0.7 or fe.gc_skew(seq) < -0.7 else 0.0

    noise = rng.uniform(-0.035, 0.035)
    score = 0.22 + gc_term + seed_term + entropy_term + start_term + end_term + window_term - penalties + noise
    return float(min(1.0, max(0.0, score)))


def generate_synthetic_data(n_samples, seed):
    print(f"[>] Generating {n_samples} synthetic guide RNAs for training...")
    rng = random.Random(seed)
    bases = list(fe.BASES)
    sequences = []
    scores = []

    for _ in range(n_samples):
        seq = "".join(rng.choices(bases, k=config.SEQUENCE_LENGTH))
        sequences.append(seq)
        scores.append(hidden_efficiency_rule(seq, rng))

    return sequences, np.array(scores, dtype=float), "synthetic"


def detect_column(df, candidates):
    lowered = {column.lower(): column for column in df.columns}
    for candidate in candidates:
        if candidate in lowered:
            return lowered[candidate]
    return None


def load_training_data(dataset_path, synthetic_samples, seed):
    if dataset_path:
        dataset_path = Path(dataset_path)
        if not dataset_path.exists():
            raise FileNotFoundError(f"Dataset not found: {dataset_path}")

        data = pd.read_csv(dataset_path)
        seq_column = detect_column(data, ["sequence", "seq", "guide", "guide_sequence", "grna", "grna_sequence"])
        target_column = detect_column(data, ["efficiency", "score", "editing_efficiency", "label", "target"])
        if not seq_column or not target_column:
            raise ValueError("Dataset must include a sequence column and an efficiency/score column.")

        data = data[[seq_column, target_column]].dropna()
        valid_rows = []
        dropped_rows = 0
        for _, row in data.iterrows():
            try:
                valid_rows.append((fe.normalize_sequence(str(row[seq_column])), float(row[target_column])))
            except (ValueError, TypeError):
                dropped_rows += 1

        if not valid_rows:
            raise ValueError("No valid sequence/label pairs were found in the provided dataset.")

        sequences, targets = zip(*valid_rows)
        targets = np.array(targets, dtype=float)
        if targets.max() > 1.0 and targets.max() <= 100.0:
            targets = targets / 100.0
        print(f"[>] Loaded {len(sequences)} labeled rows from {dataset_path.name} ({dropped_rows} dropped).")
        return list(sequences), targets, dataset_path.name

    return generate_synthetic_data(synthetic_samples, seed)


def build_model_zoo(seed):
    return {
        "random_forest": RandomForestRegressor(
            n_estimators=config.RF_N_ESTIMATORS,
            min_samples_leaf=2,
            random_state=seed,
            n_jobs=1,
        ),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=config.GB_N_ESTIMATORS,
            learning_rate=config.LEARNING_RATE,
            max_depth=3,
            random_state=seed,
        ),
        "xgboost": xgb.XGBRegressor(
            n_estimators=config.XGB_N_ESTIMATORS,
            learning_rate=config.LEARNING_RATE,
            max_depth=config.MAX_DEPTH,
            subsample=config.SUBSAMPLE,
            colsample_bytree=config.COLSAMPLE_BYTREE,
            objective="reg:squarederror",
            reg_alpha=0.05,
            reg_lambda=1.0,
            random_state=seed,
            n_jobs=1,
        ),
    }


def cross_validate_models(X_train, y_train, seed):
    splitter = KFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=seed)
    benchmark_rows = []

    for model_name, model in build_model_zoo(seed).items():
        results = cross_validate(
            model,
            X_train,
            y_train,
            cv=splitter,
            scoring={
                "mae": "neg_mean_absolute_error",
                "r2": "r2",
            },
            n_jobs=1,
        )
        benchmark_rows.append(
            {
                "model": model_name,
                "cv_mae_mean": -results["test_mae"].mean(),
                "cv_mae_std": results["test_mae"].std(),
                "cv_r2_mean": results["test_r2"].mean(),
                "cv_r2_std": results["test_r2"].std(),
            }
        )

    benchmark = pd.DataFrame(benchmark_rows).sort_values(by=["cv_mae_mean", "cv_r2_mean"], ascending=[True, False])
    return benchmark


def evaluate_predictions(y_true, predictions):
    return {
        "mae": float(mean_absolute_error(y_true, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, predictions))),
        "r2": float(r2_score(y_true, predictions)),
        "pearson": float(np.corrcoef(y_true, predictions)[0, 1]) if len(y_true) > 1 else 0.0,
    }


def train_single_experiment(X, y, test_size, seed):
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=seed,
        shuffle=True,
    )

    benchmark = cross_validate_models(X_train, y_train, seed)
    best_model_name = benchmark.iloc[0]["model"]
    best_model = build_model_zoo(seed)[best_model_name]

    print(f"[*] Training best model for split {int((1 - test_size) * 100)}:{int(test_size * 100)} -> {best_model_name}")
    best_model.fit(X_train, y_train)
    predictions = best_model.predict(X_test)
    metrics = evaluate_predictions(y_test, predictions)
    metrics["selected_model"] = best_model_name
    metrics["test_size"] = float(test_size)
    metrics["train_size"] = float(1 - test_size)

    return best_model, benchmark, metrics, (X_train, X_test, y_train, y_test, predictions)


def save_feature_importance(model, feature_names):
    if not hasattr(model, "feature_importances_"):
        return

    importance_frame = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": model.feature_importances_,
        }
    ).sort_values(by="importance", ascending=False)
    importance_frame.to_csv(config.FEATURE_IMPORTANCE_FILE, index=False)


def benchmark_splits(X, y, split_values, seed):
    rows = []
    for split in split_values:
        _, benchmark, metrics, _ = train_single_experiment(X, y, split, seed)
        rows.append(
            {
                "train_ratio": int((1 - split) * 100),
                "test_ratio": int(split * 100),
                "selected_model": metrics["selected_model"],
                "mae": metrics["mae"],
                "rmse": metrics["rmse"],
                "r2": metrics["r2"],
                "pearson": metrics["pearson"],
                "best_cv_mae": float(benchmark.iloc[0]["cv_mae_mean"]),
                "best_cv_r2": float(benchmark.iloc[0]["cv_r2_mean"]),
            }
        )
    comparison = pd.DataFrame(rows).sort_values(by="mae")
    comparison.to_csv(config.SPLIT_COMPARISON_FILE, index=False)
    return comparison


def parse_args():
    parser = argparse.ArgumentParser(description="Train and benchmark the Genome-X guide efficiency model.")
    parser.add_argument("--dataset", type=str, default=None, help="Optional CSV dataset with sequence and efficiency columns.")
    parser.add_argument("--samples", type=int, default=config.SYNTHETIC_SAMPLES, help="Synthetic sample count when no real dataset is supplied.")
    parser.add_argument("--test-size", type=float, default=config.DEFAULT_TEST_SIZE, help="Holdout ratio, for example 0.30 for a 70:30 split.")
    parser.add_argument(
        "--benchmark-splits",
        type=float,
        nargs="*",
        default=config.BENCHMARK_SPLITS,
        help="Evaluate multiple train:test ratios before saving the final model.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    set_global_seed(config.RANDOM_STATE)

    sequences, targets, source_name = load_training_data(args.dataset, args.samples, config.RANDOM_STATE)
    print(f"[*] Training source: {source_name}")
    print(f"[*] Extracting advanced sequence features from {len(sequences)} guides...")
    X = fe.encode_sequence(sequences)

    benchmark_splits_to_run = sorted(set([args.test_size] + list(args.benchmark_splits)))
    print(f"[*] Benchmarking split configurations: {', '.join(f'{int((1 - split) * 100)}:{int(split * 100)}' for split in benchmark_splits_to_run)}")
    split_comparison = benchmark_splits(X, targets, benchmark_splits_to_run, config.RANDOM_STATE)

    final_model, benchmark, metrics, _ = train_single_experiment(X, targets, args.test_size, config.RANDOM_STATE)
    save_feature_importance(final_model, list(X.columns))

    bundle = {
        "model": final_model,
        "feature_columns": list(X.columns),
        "training_source": source_name,
        "metrics": metrics,
        "benchmark": benchmark.to_dict(orient="records"),
        "split_comparison": split_comparison.to_dict(orient="records"),
        "sequence_length": config.SEQUENCE_LENGTH,
        "random_state": config.RANDOM_STATE,
    }
    joblib.dump(bundle, config.MODEL_FILE)

    metrics_report = {
        "training_source": source_name,
        "selected_model": metrics["selected_model"],
        "metrics": metrics,
        "benchmark": benchmark.to_dict(orient="records"),
        "split_comparison": split_comparison.to_dict(orient="records"),
        "sequence_length": config.SEQUENCE_LENGTH,
        "random_state": config.RANDOM_STATE,
        "sample_count": len(sequences),
    }
    with open(config.METRICS_FILE, "w", encoding="utf-8") as handle:
        json.dump(metrics_report, handle, indent=2)

    print("\n------------------------------------------------")
    print("   Genome-X Training Report")
    print(f"   Training source:            {source_name}")
    print(f"   Selected model:             {metrics['selected_model']}")
    print(f"   Train/Test split:           {int((1 - args.test_size) * 100)}:{int(args.test_size * 100)}")
    print(f"   Mean Absolute Error:        {metrics['mae']:.4f}")
    print(f"   Root Mean Squared Error:    {metrics['rmse']:.4f}")
    print(f"   R-Squared Score:            {metrics['r2']:.4f}")
    print(f"   Pearson Correlation:        {metrics['pearson']:.4f}")
    print("------------------------------------------------\n")
    print(f"[OK] Model bundle saved to: {config.MODEL_FILE}")
    print(f"[OK] Metrics JSON saved to: {config.METRICS_FILE}")
    print(f"[OK] Split benchmark saved to: {config.SPLIT_COMPARISON_FILE}")
    print(f"[OK] Feature importance saved to: {config.FEATURE_IMPORTANCE_FILE}")


if __name__ == "__main__":
    main()
