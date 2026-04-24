from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

# Core files
MODEL_FILE = BASE_DIR / "genome_x_xgboost.model"
INPUT_FASTA = BASE_DIR / "input.fasta"
OUTPUT_CSV = BASE_DIR / "predicted_efficiency.csv"
FINAL_OUTPUT_FILE = BASE_DIR / "final_filtered_gRNAs.csv"

# Reporting artifacts
METRICS_FILE = BASE_DIR / "training_metrics.json"
SPLIT_COMPARISON_FILE = BASE_DIR / "split_benchmark.csv"
FEATURE_IMPORTANCE_FILE = BASE_DIR / "feature_importance.csv"
PREDICTION_SUMMARY_FILE = BASE_DIR / "prediction_summary.json"

# Data settings
SEQUENCE_LENGTH = 20
PAM_LENGTH = 3
PAM_SUFFIX = "GG"
SYNTHETIC_SAMPLES = 5000
DEFAULT_TEST_SIZE = 0.30  # 70:30 split
BENCHMARK_SPLITS = [0.20, 0.30]
CV_FOLDS = 5
RANDOM_STATE = 42

# Model search space
RF_N_ESTIMATORS = 350
GB_N_ESTIMATORS = 250
XGB_N_ESTIMATORS = 450
LEARNING_RATE = 0.05
MAX_DEPTH = 5
SUBSAMPLE = 0.85
COLSAMPLE_BYTREE = 0.85

# Inference ranking
MIN_QUALIFIED_SCORE = 0.70
TOP_N_EXPORT = 25
