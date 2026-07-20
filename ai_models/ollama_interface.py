"""
ollama_interface.py
--------------------
Interface module for interacting with the Ollama local API.
Used to benchmark local LLMs such as llama3, mistral, and phi3.

API Base URL: http://localhost:11434/api/generate
"""

import requests

OLLAMA_API_URL = "http://localhost:11434/api/generate"
REQUEST_TIMEOUT = 120  # seconds; increase for larger models or slower hardware


def run_model(model_name: str, prompt: str) -> str:
    """
    Send a prompt to a locally running Ollama model and return its response.

    Args:
        model_name (str): The name of the Ollama model to query (e.g., "llama3", "mistral", "phi3").
        prompt (str): The input prompt to send to the model.

    Returns:
        str: The generated text response from the model, or an error message if the request fails.
    """
    payload = {
        "model": model_name,
        "prompt": prompt,
        "stream": False,
    }

    try:
        response = requests.post(
            OLLAMA_API_URL,
            json=payload,
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()

        data = response.json()
        return data.get("response", "[No response field found in API output]")

    except requests.exceptions.ConnectionError:
        return (
            f"[Connection Error] Could not reach Ollama at {OLLAMA_API_URL}. "
            "Ensure the Ollama server is running (run `ollama serve`)."
        )
    except requests.exceptions.Timeout:
        return (
            f"[Timeout Error] The request to model '{model_name}' timed out after "
            f"{REQUEST_TIMEOUT} seconds. Consider increasing REQUEST_TIMEOUT."
        )
    except requests.exceptions.HTTPError as e:
        return (
            f"[HTTP Error] {e.response.status_code} received from Ollama API. "
            f"Details: {e.response.text}"
        )
    except requests.exceptions.RequestException as e:
        return f"[Request Error] An unexpected error occurred: {e}"
    except (KeyError, ValueError) as e:
        return f"[Parse Error] Failed to parse Ollama API response: {e}"
