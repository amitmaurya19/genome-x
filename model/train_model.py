import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
import random
import feature_engineering as fe
import config

def generate_synthetic_data(n_samples=2000):
    """
    Generates a synthetic dataset to SIMULATE the Doench 2016 data.
    (Since we don't have the 50MB CSV file, we simulate it for the demo).
    """
    print(f"[>] Generating {n_samples} synthetic DNA sequences for training...")
    bases = ['A', 'T', 'G', 'C']
    sequences = []
    scores = []
    
    for _ in range(n_samples):
        seq = "".join(random.choices(bases, k=20))
        sequences.append(seq)
        gc = fe.calculate_gc(seq)
        score = 0.5 
        if 40 <= gc <= 60: score += 0.3
        if seq.startswith('G'): score += 0.1
        if 'TTTT' in seq: score -= 0.2
        noise = random.uniform(-0.05, 0.05)
        final_score = min(1.0, max(0.0, score + noise))
        scores.append(final_score)
        
    return sequences, scores

def main():

    sequences, y = generate_synthetic_data()
    print("[*] Extracting Biological Features...")
    X = fe.encode_sequence(sequences)
    
    print(f"[*] Splitting Data: {100*(1-config.TEST_SIZE)}% Train, {100*config.TEST_SIZE}% Test")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE
    )
    
    print("[*] Initializing XGBoost Regressor...")
    model = xgb.XGBRegressor(
        n_estimators=config.N_ESTIMATORS,
        learning_rate=config.LEARNING_RATE,
        max_depth=config.MAX_DEPTH,
        objective='reg:squarederror'
    )
    print("[>] Training Model...")
    model.fit(X_train, y_train)
    print("[*] Evaluating Performance...")
    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)
    print("\n------------------------------------------------")
    print(f"   Model Accuracy Report:")
    print(f"   Mean Absolute Error (MAE): {mae:.4f}")
    print(f"   R-Squared Score (R2):      {r2:.4f}")
    print("------------------------------------------------\n")
    joblib.dump(model, config.MODEL_FILE)
    print(f"[OK] Trained model saved to: {config.MODEL_FILE}")

if __name__ == "__main__":
    main()