# GEMINI Project Context: Toss CTR Prediction Challenge

## Project Overview

This project is focused on the Toss Click-Through Rate (CTR) Prediction Challenge. The goal is to predict whether a user will click on a given item based on their historical interaction sequence and other features.

The primary approach demonstrated in this repository is a baseline model using a hybrid architecture. It combines a Long Short-Term Memory (LSTM) network to process user interaction sequences (`seq`) with a Multi-Layer Perceptron (MLP) to handle other tabular features.

The project is implemented in Python using Jupyter Notebooks and the PyTorch deep learning framework.

**Key Technologies:**
*   Python
*   Jupyter Notebook
*   Pandas
*   PyTorch
*   scikit-learn
*   PyArrow

## Building and Running

This project is contained within Jupyter Notebooks and does not have a separate build process. To run the model, you need to execute the cells within the main notebook.

**Dependencies:**

The project runs in a Python virtual environment (`.venv`). The key dependencies are:
*   `pandas`
*   `numpy`
*   `torch`
*   `scikit-learn`
*   `pyarrow`
*   `tqdm`

These can be installed via pip:
```bash
# Activate your virtual environment first
pip install pandas numpy torch scikit-learn pyarrow tqdm
```

**Running the Baseline Model:**

1.  **Navigate to the `src` directory.**
2.  **Open the notebook:** `[Baseline]_Sequence LSTM + MLP 기반 CTR 예측.ipynb` in a Jupyter environment.
3.  **Execute the cells sequentially:** The notebook is designed to be run from top to bottom. It will:
    *   Load the `train.parquet` and `test.parquet` data from the `../data` directory.
    *   Perform down-sampling to balance the dataset.
    *   Define the `TabularSeqModel` (LSTM + MLP).
    *   Train the model.
    *   Perform inference on the test set.
    *   Generate a submission file named `baseline_submit.csv` in the root directory.

## Development Conventions

*   **Configuration:** Hyperparameters and other settings (e.g., `BATCH_SIZE`, `EPOCHS`, `LEARNING_RATE`) are managed in a central `CFG` dictionary at the beginning of the notebook.
*   **Reproducibility:** A `seed_everything` function is used to set random seeds for `random`, `numpy`, and `torch` to ensure that results are reproducible.
*   **Data Handling:** Data is loaded from parquet files. The baseline notebook demonstrates a down-sampling technique to handle the class imbalance inherent in CTR prediction tasks.
*   **Modeling:** The core logic is encapsulated in PyTorch `Dataset` and `Module` classes. The user's interaction history is treated as a sequence and processed by an LSTM, while other features are treated as tabular data and processed by an MLP. The outputs are then combined for the final prediction.
