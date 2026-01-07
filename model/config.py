# ==================================================
# Genome-X: Configuration & Hyperparameters
# ==================================================

# File Paths
MODEL_FILE = "genome_x_xgboost.model"
INPUT_FASTA = "input.fasta"
OUTPUT_CSV = "predicted_efficiency.csv"
FINAL_OUTPUT_FILE = "final_filtered_gRNAs.csv"  # <--- This was missing!

# Hyperparameters (Matches Slide 4)
TEST_SIZE = 0.20  # 80/20 Split
RANDOM_STATE = 42
N_ESTIMATORS = 100
LEARNING_RATE = 0.1
MAX_DEPTH = 5

# Feature Settings
SEQUENCE_LENGTH = 20  # 20nt Guide RNA