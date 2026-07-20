"""
benchmark_engine.py
--------------------
Core benchmarking module for the local AI model benchmarking system.
Measures performance metrics (response time, CPU, RAM, response length)
for Ollama-hosted models using the run_model interface.

Usage:
    from backend.benchmark_engine import benchmark_model
    metrics = benchmark_model("phi3", "Explain neural networks.")
"""

import time
import psutil

from ai_models.ollama_interface import run_model
from backend.token_metrics import measure_token_speed
from backend.answer_scorer import score_answer


def benchmark_model(model_name: str, prompt: str, category: str = "general") -> dict:
    """
    Run a model and collect performance metrics for a single inference call.

    Metrics captured:
        - response_time  : Wall-clock seconds from request start to response received.
        - cpu_usage      : CPU utilisation (%) averaged over the request duration.
        - memory_usage   : RAM consumed by the current process (MB) at response time.
        - response_length: Character count of the model's generated text.

    Args:
        model_name (str): Ollama model identifier (e.g., "phi3", "llama3", "mistral").
        prompt     (str): Input prompt sent to the model.
        category   (str): Prompt category label (e.g., "Reasoning", "Coding").
                          Defaults to "general" when not specified.

    Returns:
        dict: A flat dictionary containing all metrics plus the raw model response.
    """

    # --- CPU baseline: start interval measurement before the request ---
    psutil.cpu_percent(interval=None)  # first call primes the counter; result discarded

    # --- Record start time ---
    start_time = time.perf_counter()

    # --- Run the model (blocking call) ---
    response_text = run_model(model_name, prompt)

    # --- Record end time ---
    end_time = time.perf_counter()

    # --- Compute response time ---
    response_time = round(end_time - start_time, 4)  # seconds, 4 decimal places

    # --- CPU usage: percentage over the elapsed interval ---
    cpu_usage = psutil.cpu_percent(interval=None)  # non-blocking read since last call

    # --- RAM usage: RSS memory of this process in megabytes ---
    process = psutil.Process()
    memory_info = process.memory_info()
    memory_usage_mb = round(memory_info.rss / (1024 ** 2), 2)  # bytes → MB

    # --- Response length: character count of generated text ---
    response_length = len(response_text)

    # --- Token speed metrics ---
    token_metrics = measure_token_speed(response_text, response_time)

    # --- Quality score: LLM-as-judge evaluation via phi3 ---
    quality_score = score_answer(prompt, response_text)

    # --- Build and return the metrics dictionary ---
    return {
        "model":             model_name,
        "category":          category,                            # prompt category label
        "prompt":            prompt,
        "response":          response_text,
        "response_text":     response_text,                       # alias saved to CSV
        "response_time":     response_time,                       # seconds
        "cpu_usage":         cpu_usage,                           # percent (0–100)
        "memory_usage":      memory_usage_mb,                     # megabytes
        "response_length":   response_length,                     # characters
        "token_count":       token_metrics["token_count"],         # estimated tokens
        "tokens_per_second": token_metrics["tokens_per_second"],   # tokens/s
        "quality_score":     quality_score,                       # 1–10 (-1 if failed)
    }
