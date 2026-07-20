"""
run_benchmark.py
-----------------
Entry point for running benchmarks across multiple local Ollama models.
Loads prompts from prompts/prompts.json and benchmarks each model against
every prompt category, storing results including the category name.

Usage (run from project root):
    python backend/run_benchmark.py
"""

import sys
import os
import json

# Ensure the project root is on sys.path so packages are importable
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.benchmark_engine import benchmark_model
from data.save_results import save_results

# --- Configuration ---
MODELS = ["phi3", "mistral", "llama3"]
PROMPTS_FILE = os.path.join(os.path.dirname(__file__), "..", "prompts", "prompts.json")


def load_prompts(filepath: str) -> list[dict]:
    """
    Load prompt categories from a JSON file.

    Args:
        filepath (str): Absolute path to prompts.json.

    Returns:
        list[dict]: List of {"category": ..., "prompt": ...} dicts.

    Raises:
        FileNotFoundError: If the prompts file does not exist.
        ValueError: If the JSON structure is invalid.
    """
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"Prompts file not found: {filepath}")

    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    prompts = data.get("prompts", [])
    if not prompts:
        raise ValueError("prompts.json contains no prompt entries under the 'prompts' key.")

    return prompts


def print_results(metrics: dict) -> None:
    """Pretty-print the benchmark metrics for a single model + category run."""
    separator = "=" * 60
    print(f"\n{separator}")
    print(f"  Model          : {metrics['model']}")
    print(f"  Category       : {metrics['category']}")
    print(f"  Response Time  : {metrics['response_time']} s")
    print(f"  CPU Usage      : {metrics['cpu_usage']} %")
    print(f"  Memory Usage   : {metrics['memory_usage']} MB")
    print(f"  Response Length: {metrics['response_length']} characters")
    print(f"{separator}")
    # Print up to 300 characters of the response for readability
    preview = metrics["response"][:300]
    if len(metrics["response"]) > 300:
        preview += "..."
    print(f"  Response Preview:\n\n  {preview}")
    print(separator)


def main():
    # --- Load prompts ---
    prompts = load_prompts(PROMPTS_FILE)
    total_runs = len(MODELS) * len(prompts)

    print(f"\n📂 Loaded {len(prompts)} prompt category/categories from prompts.json")
    print(f"🤖 Models     : {', '.join(MODELS)}")
    print(f"🔢 Total runs : {total_runs}\n")

    all_results = []

    # --- Loop over prompt categories then models ---
    for prompt_entry in prompts:
        category = prompt_entry["category"]
        prompt   = prompt_entry["prompt"]

        print(f"\n{'─' * 60}")
        print(f"  📁 Category : {category}")
        print(f"  💬 Prompt   : {prompt[:80]}{'...' if len(prompt) > 80 else ''}")
        print(f"{'─' * 60}")

        for model in MODELS:
            print(f"\n  ⏳ Benchmarking '{model}'...")
            metrics = benchmark_model(model, prompt, category=category)
            all_results.append(metrics)
            print_results(metrics)

    # --- Save all results to CSV ---
    saved_path = save_results(all_results)
    print(f"\n💾 Results saved to: {saved_path}")
    print(f"✅ Benchmark complete. {len(all_results)} run(s) recorded.\n")


if __name__ == "__main__":
    main()
