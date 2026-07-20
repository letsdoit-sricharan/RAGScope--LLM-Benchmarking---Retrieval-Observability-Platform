"""
answer_scorer.py
-----------------
Module for automatic answer quality scoring using a local LLM via Ollama.
The evaluator model (phi3) scores a given answer on correctness, clarity,
and completeness, returning an integer score between 1 and 10.

Usage:
    from backend.answer_scorer import score_answer

    score = score_answer(
        prompt="Explain machine learning in simple terms.",
        answer="Machine learning is a type of AI that learns from data..."
    )
    print(score)  # e.g. 8
"""

import re
import ollama

# Model used as the evaluator — kept separate from the models being benchmarked
EVALUATOR_MODEL = "phi3"

EVALUATION_TEMPLATE = """\
Evaluate the quality of this AI answer.
Give a score between 1 and 10 based on:
- correctness
- clarity
- completeness

Prompt:
{prompt}

Answer:
{answer}

Return ONLY the number.\
"""


def score_answer(prompt: str, answer: str) -> int:
    """
    Score the quality of a model-generated answer using phi3 as the evaluator.

    The evaluator is given a structured rubric and asked to return a single
    integer between 1 (poor) and 10 (excellent). Any non-numeric content
    in the response is stripped before parsing.

    Args:
        prompt (str): The original benchmark prompt sent to the model.
        answer (str): The model's generated response to evaluate.

    Returns:
        int: Quality score in range [1, 10].
             Returns -1 if the evaluator output cannot be parsed.
    """
    # Build the evaluation prompt
    evaluation_prompt = EVALUATION_TEMPLATE.format(prompt=prompt, answer=answer)

    try:
        # Call the evaluator model via the Ollama Python library
        response = ollama.generate(model=EVALUATOR_MODEL, prompt=evaluation_prompt)
        raw_output = response.get("response", "").strip()

        # Extract the first integer found in the output
        match = re.search(r"\b(\d+)\b", raw_output)
        if not match:
            print(f"[answer_scorer] Could not parse score from output: {raw_output!r}")
            return -1

        score = int(match.group(1))

        # Clamp to valid range in case the evaluator goes out of bounds
        return max(1, min(score, 10))

    except ollama.ResponseError as e:
        print(f"[answer_scorer] Ollama API error: {e}")
        return -1
    except Exception as e:
        print(f"[answer_scorer] Unexpected error during scoring: {e}")
        return -1
