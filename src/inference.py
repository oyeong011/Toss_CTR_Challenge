import polars as pl
import xgboost as xgb
import pandas as pd
import time
import os

def main():
    """
    Main inference pipeline for the v4 model.
    """
    print("🚀 Starting inference for v4 model...")

    # --- 1. Define Paths ---
    train_path = "data/train.parquet"
    test_path = "data/test.parquet"
    model_path = "models/xgb_model_v4.json"
    sample_submission_path = "data/sample_submission.csv"
    submission_output_path = "submission_v4.csv"

    start_time = time.time()

    # --- 2. Create Aggregation Features from Training Data ---
    print("🛠️ Creating aggregation features from training data...")
    df_train = pl.read_parquet(train_path, columns=['inventory_id', 'age_group', 'clicked', 'seq'])

    # Cast dtypes on training data BEFORE aggregation
    df_train = df_train.with_columns([
        pl.col("clicked").cast(pl.UInt8, strict=False),
        pl.col("age_group").cast(pl.UInt8, strict=False),
        pl.col("inventory_id").cast(pl.Int64, strict=False),
    ])

    # Create base features on train set to calculate aggregations
    df_train = df_train.with_columns([
        pl.col("seq").str.split(",").list.len().alias("seq_length"),
        pl.col("seq").str.split(",").list.n_unique().alias("unique_items"),
    ]).with_columns([
        (pl.col("unique_items") / pl.col("seq_length")).alias("diversity_ratio").fill_null(0)
    ])

    # Calculate aggregations
    inv_aggs = df_train.group_by("inventory_id").agg([
        pl.mean("clicked").alias("inv_mean_click_rate"),
        pl.mean("age_group").alias("inv_mean_age_group"),
        pl.mean("seq_length").alias("inv_mean_seq_length"),
        pl.len().alias("inv_count")
    ])
    age_aggs = df_train.group_by("age_group").agg([
        pl.mean("clicked").alias("age_mean_click_rate"),
        pl.mean("seq_length").alias("age_mean_seq_length"),
        pl.mean("diversity_ratio").alias("age_mean_diversity_ratio"),
        pl.len().alias("age_count")
    ])

    # --- 3. Process Test Data ---
    print("🛠️ Processing test data...")
    df_test = pl.read_parquet(test_path)

    # Create base features on test set
    df_test = df_test.with_columns([
        pl.col("seq").str.split(",").list.len().alias("seq_length"),
        pl.col("seq").str.split(",").list.n_unique().alias("unique_items"),
    ]).with_columns([
        (pl.col("unique_items") / pl.col("seq_length")).alias("diversity_ratio").fill_null(0)
    ])

    # **CRITICAL FIX**: Cast join keys on test data to match aggregation key dtypes
    df_test = df_test.with_columns([
        pl.col("inventory_id").cast(pl.Int64, strict=False),
        pl.col("age_group").cast(pl.UInt8, strict=False)
    ])

    # Join aggregations calculated from the training set
    df_test = df_test.join(inv_aggs, on="inventory_id", how="left")
    df_test = df_test.join(age_aggs, on="age_group", how="left")

    # Drop and fill nulls
    df_test = df_test.drop("seq", "unique_items")
    df_test = df_test.fill_null(0)

    # --- 4. Predict ---
    print("🔮 Making predictions...")
    X_test_pd = df_test.drop("ID").to_pandas()
    test_ids = df_test["ID"]

    # Ensure dtypes are correct for XGBoost
    categorical_cols = ['gender', 'age_group', 'inventory_id', 'day_of_week', 'hour']
    for col in categorical_cols:
        if col in X_test_pd.columns:
            X_test_pd[col] = X_test_pd[col].astype('category')

    # Load model and predict
    xgb_model = xgb.XGBClassifier()
    xgb_model.load_model(model_path)
    predictions = xgb_model.predict_proba(X_test_pd)[:, 1]

    # --- 5. Create Submission File ---
    print(f"✍️ Creating submission file at {submission_output_path}...")
    sample_submission = pd.read_csv(sample_submission_path)
    
    pred_df = pd.DataFrame({'ID': test_ids.to_pandas(), 'clicked': predictions})

    # Merge with sample submission to guarantee correct order and IDs
    submission_df = sample_submission[['ID']].merge(pred_df, on='ID', how='left')

    submission_df.to_csv(submission_output_path, index=False)
    
    end_time = time.time()
    print(f"🎉 Submission file created successfully in {end_time - start_time:.2f} seconds!")


if __name__ == "__main__":
    main()