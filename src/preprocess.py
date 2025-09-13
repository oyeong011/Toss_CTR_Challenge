import polars as pl
import time
import os

def main():
    """
    Processes the raw training data using window functions for robust
    and efficient feature engineering.
    """
    print("🚀 Starting preprocessing v4 (using window functions)...")

    # --- 1. Define Paths ---
    input_path = "data/train.parquet"
    output_path = "data/train_processed_v4.parquet" # New output file
    output_dir = os.path.dirname(output_path)

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"📂 Created directory: {output_dir}")

    start_time = time.time()

    # --- 2. Load and Feature Engineering Plan ---
    lazy_df = pl.scan_parquet(input_path)
    print(f"✅ Loaded {input_path} lazily.")

    # Define the full feature engineering plan using method chaining
    lazy_df = (
        lazy_df
        .with_columns([
            # Cast dtypes early
            pl.col("clicked").cast(pl.UInt8, strict=False),
            pl.col("age_group").cast(pl.UInt8, strict=False),
            pl.col("inventory_id").cast(pl.Int64, strict=False),
        ])
        .with_columns([
            # Base sequence features
            pl.col("seq").str.split(",").list.len().alias("seq_length"),
            pl.col("seq").str.split(",").list.n_unique().alias("unique_items"),
        ])
        .with_columns([
            # Diversity ratio
            (pl.col("unique_items") / pl.col("seq_length")).alias("diversity_ratio").fill_null(0)
        ])
        .with_columns([
            # Aggregation features using window functions (.over())
            pl.mean("clicked").over("inventory_id").alias("inv_mean_click_rate"),
            pl.mean("age_group").over("inventory_id").alias("inv_mean_age_group"),
            pl.mean("seq_length").over("inventory_id").alias("inv_mean_seq_length"),
            pl.len().over("inventory_id").alias("inv_count"),
            
            pl.mean("clicked").over("age_group").alias("age_mean_click_rate"),
            pl.mean("seq_length").over("age_group").alias("age_mean_seq_length"),
            pl.mean("diversity_ratio").over("age_group").alias("age_mean_diversity_ratio"),
            pl.len().over("age_group").alias("age_count"),
        ])
        .drop("seq", "unique_items") # Drop original seq and intermediate columns
    )
    
    print("🛠️ Feature engineering plan created using window functions.")
    print(f"✅ Final columns: {lazy_df.columns}")

    # --- 3. Execution and Save ---
    print(f"💾 Executing plan and writing to {output_path}...")
    lazy_df.sink_parquet(output_path)

    end_time = time.time()
    print(f"🎉 Preprocessing v4 complete in {end_time - start_time:.2f} seconds.")


if __name__ == "__main__":
    main()