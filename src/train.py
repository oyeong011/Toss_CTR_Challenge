
import polars as pl
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
import time
import os

def main():
    """
    Trains the final XGBoost model on the v4 dataset.
    """
    print("🚀 Starting FINAL model training with v4 data...")

    # --- 1. Load Full Data ---
    input_path = "data/train_processed_v4.parquet"
    model_output_path = "models/xgb_model_v4.json"

    if not os.path.exists(input_path):
        print(f"❌ Error: Processed data not found at {input_path}")
        print("Please run preprocess.py first.")
        return

    print(f"💾 Loading FULL preprocessed data from {input_path}...")
    df = pl.read_parquet(input_path)

    pandas_df = df.to_pandas()
    del df # Free up memory
    print(f"✅ Data loaded. Shape: {pandas_df.shape}")

    # --- 2. Prepare Data for Training ---
    print("🛠️ Preparing data for training...")

    # Convert original categorical columns
    categorical_cols = ['gender', 'age_group', 'inventory_id', 'day_of_week', 'hour']
    for col in categorical_cols:
        if col in pandas_df.columns:
            pandas_df[col] = pandas_df[col].astype('category')
    print(f"✅ Original categoricals converted.")

    # Robustly convert any remaining object columns to numeric
    for col in pandas_df.columns:
        if pandas_df[col].dtype == 'object':
            print(f"Found object column '{col}', converting to float...")
            pandas_df[col] = pd.to_numeric(pandas_df[col], errors='coerce').fillna(0)
    print("✅ All object columns handled.")

    # Define features (X) and target (y)
    X = pandas_df.drop("clicked", axis=1)
    y = pandas_df["clicked"]

    # Split data
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.1, random_state=42, stratify=y
    )
    print(f"Split data into Train: {X_train.shape} and Val: {X_val.shape}")

    # --- 3. Configure and Train XGBoost Model ---
    
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    print(f"⚖️ Calculated scale_pos_weight: {scale_pos_weight:.2f}")

    print("⚙️ Configuring XGBoost model with best hyperparameters...")
    
    best_params = {
        'learning_rate': 0.02875043057155161,
        'max_depth': 8,
        'subsample': 0.8334310076419764,
        'colsample_bytree': 0.6759500341909451,
        'min_child_weight': 11,
        'gamma': 0.2694336222455834,
        'lambda': 0.00408577240935214,
        'alpha': 4.785063816231133e-08,
    }

    xgb_model = xgb.XGBClassifier(
        **best_params,
        n_estimators=2000,
        enable_categorical=True,
        scale_pos_weight=scale_pos_weight,
        callbacks=[xgb.callback.EarlyStopping(rounds=50, save_best=True)],
        objective='binary:logistic',
        eval_metric='logloss',
        random_state=42,
        n_jobs=-1
    )

    print("🏃‍♂️ Starting final training on full dataset...")
    start_time = time.time()

    xgb_model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=100
    )

    end_time = time.time()
    print(f"🎉 Final training complete in {end_time - start_time:.2f} seconds.")

    # --- 4. Save Model ---
    print(f"💾 Saving tuned model to {model_output_path}...")
    xgb_model.save_model(model_output_path)
    print(f"✅ Tuned model saved successfully.")


if __name__ == "__main__":
    main()
