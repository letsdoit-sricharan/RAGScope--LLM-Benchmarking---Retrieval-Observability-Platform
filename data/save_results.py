"""
save_results.py
----------------
Persistence module for the local AI model benchmarking system.
Saves benchmark results to a CSV file, appending to existing data
or creating the file if it does not yet exist.

Usage:
    from data.save_results import save_results
    save_results(results_list)
"""

import os
import pandas as pd

# Path to the output CSV file (same directory as this module)
RESULTS_FILE = os.path.join(os.path.dirname(__file__), "benchmark_results.csv")

# Ordered columns to persist — raw response excluded from original but now included as response_text
COLUMNS = [
    "model",
    "category",
    "response_time",
    "cpu_usage",
    "memory_usage",
    "response_length",
    "token_count",
    "tokens_per_second",
    "quality_score",
    "response_text",
]


def save_results(results_list: list[dict]) -> str:
    """
    Save a list of benchmark result dictionaries to benchmark_results.csv.

    Behaviour:
        - If the CSV file already exists, results are appended without
          rewriting the header row.
        - If the CSV file does not exist, it is created with a header row.

    Args:
        results_list (list[dict]): One or more result dicts as returned by
                                   benchmark_model(), each containing at minimum
                                   the keys defined in COLUMNS.

    Returns:
        str: Absolute path to the CSV file that was written.

    Raises:
        ValueError: If results_list is empty or missing required columns.
    """
    if not results_list:
        raise ValueError("results_list is empty — nothing to save.")

    # Extract only the required columns; ignore extras like 'prompt' and 'response'
    try:
        df = pd.DataFrame(results_list)[COLUMNS]
    except KeyError as missing:
        raise ValueError(
            f"One or more required columns are missing from results: {missing}. "
            f"Expected columns: {COLUMNS}"
        ) from missing

    file_exists = os.path.isfile(RESULTS_FILE)

    # Append to existing file or create a new one
    df.to_csv(
        RESULTS_FILE,
        mode="a",           # append mode — pandas handles the seek position
        header=not file_exists,  # write header only when creating a new file
        index=False,
    )

    return RESULTS_FILE
