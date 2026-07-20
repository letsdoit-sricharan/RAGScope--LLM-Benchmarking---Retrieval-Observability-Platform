"""
test_models.py
--------------
Quick smoke test for the Ollama interface module.
Sends a single prompt to the phi3 model and prints the response.

Usage (run from project root):
    python backend/test_models.py
"""

import sys
import os

# Ensure the project root is on sys.path so the ai_models package is importable
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ai_models.ollama_interface import run_model

MODEL_NAME = "phi3"
PROMPT = "What is artificial intelligence?"


def main():
    print(f"Model  : {MODEL_NAME}")
    print(f"Prompt : {PROMPT}")
    print("-" * 60)

    response = run_model(MODEL_NAME, PROMPT)

    print("Response:")
    print(response)


if __name__ == "__main__":
    main()
