import polars as pl
import xgboost as xgb
from sklearn.model_selection import train_test_split
import optuna
import time
import os

# --- Global Settings ---
INPUT_PATH = "data/train_processed.parquet"
N_TRIALS = 50  # Number of tuning trials
SAMPLE_FRACTION = 0.3  # Use 30% of the data for faster tuning

def objective(trial: optuna.Trial, X_train, y_train, X_val, y_val):
    """
    The objective function for Optuna to optimize.
    """
    # --- 1. Define Hyperparameter Search Space ---
    params = {
        'objective': 'binary:logistic',
        'eval_metric': 'logloss',
        'random_state': 42,
        'n_jobs': -1,
        'enable_categorical': True,

        # Hyperparameters to tune
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'max_depth': trial.suggest_int('max_depth', 4, 12),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 20),
        'gamma': trial.suggest_float('gamma', 0, 5),
        'lambda': trial.suggest_float('lambda', 1e-8, 1.0, log=True), # L2 regularization
        'alpha': trial.suggest_float('alpha', 1e-8, 1.0, log=True),   # L1 regularization
    }

    # --- 2. Train the Model ---
    # Callbacks are passed to the constructor in this version of XGBoost
    model = xgb.XGBClassifier(
        **params, 
        n_estimators=1000,
        callbacks=[optuna.integration.XGBoostPruningCallback(trial, "validation_0-logloss"),
                   xgb.callback.EarlyStopping(rounds=50, save_best=True)]
    )
    
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )

    # --- 3. Return the Score ---
    # Optuna will minimize this value
    return model.best_score

def main():
    """
    Main function to run the hyperparameter tuning.
    """
    print(f"🚀 Starting hyperparameter tuning for {N_TRIALS} trials...")
    print(f"Sampling {SAMPLE_FRACTION*100}% of the data.")

    # --- Load and Sample Data ---
    df = pl.read_parquet(INPUT_PATH)
    df_sample = df.sample(fraction=SAMPLE_FRACTION, shuffle=True, seed=42)
    pandas_df = df_sample.to_pandas()
    del df, df_sample
    print(f"✅ Data loaded and sampled. Shape: {pandas_df.shape}")

    # --- Prepare Data ---
    categorical_cols = ['gender', 'age_group', 'inventory_id', 'day_of_week', 'hour']
    for col in categorical_cols:
        if col in pandas_df.columns:
            pandas_df[col] = pandas_df[col].astype('category')

    X = pandas_df.drop("clicked", axis=1)
    y = pandas_df["clicked"]
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # --- Run Optuna Study ---
    study = optuna.create_study(direction='minimize', pruner=optuna.pruners.MedianPruner())
    
    start_time = time.time()
    study.optimize(lambda trial: objective(trial, X_train, y_train, X_val, y_val), n_trials=N_TRIALS)
    end_time = time.time()

    # --- Print Results ---
    print(f"\n🎉 Tuning complete in {end_time - start_time:.2f} seconds.")
    print(f"Number of finished trials: {len(study.trials)}")
    print("Best trial:")
    trial = study.best_trial

    print(f"  Value (logloss): {trial.value}")
    print("  Params: ")
    for key, value in trial.params.items():
        print(f"    {key}: {value}")


if __name__ == "__main__":
    main()