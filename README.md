# 🤖 Local SLM Benchmark Dashboard

> A Python-powered benchmarking system for evaluating local Small Language Models (SLMs) running through [Ollama](https://ollama.com). Compare **Phi-3**, **Mistral**, and **Llama3** across response quality, speed, and resource efficiency — all from an interactive Streamlit dashboard.

![alt text](<Screenshot 2026-03-11 124210.png>)

---

## 📌 Project Overview

The **Local SLM Benchmark Dashboard** is an end-to-end AI benchmarking tool designed to run structured performance tests on locally hosted language models. Instead of relying on cloud APIs, all models run on your machine via Ollama. The system sends prompts from a curated JSON file, measures a comprehensive set of metrics for each model, scores the output quality using an LLM-as-judge approach, and visualises all results in a real-time Streamlit dashboard.

This project is ideal for researchers, engineers, and AI enthusiasts who want an objective, reproducible way to compare the performance of open-source LLMs on consumer hardware.

---

## ✨ Key Features

- 🔁 **Multi-model benchmarking** — runs Phi-3, Mistral, and Llama3 sequentially against every prompt category
- 📂 **JSON-driven prompts** — categorised prompts (General Knowledge, Reasoning, Coding, Creative Writing, Summarisation) loaded from `prompts/prompts.json`
- 📊 **Rich performance metrics** — response time, CPU/RAM usage, token count, tokens per second, and response length
- 🎯 **Automatic quality scoring** — uses Phi-3 as an LLM judge to score each answer 1–10 on correctness, clarity, and completeness
- 💾 **Persistent results** — all runs append to `benchmark_results.csv` for historical tracking
- 🏆 **Interactive leaderboard** — models ranked by average quality score with 🥇🥈🥉 medals
- 💬 **Response comparison** — expandable side-by-side view of what each model actually generated
- 🔍 **Sidebar filters** — filter all charts and tables by model and prompt category

![alt text](<Screenshot 2026-03-12 094049.png>)

---

## 🧠 Models Used

| Model | Developer | Strengths |
|---|---|---|
| **Phi-3** | Microsoft | Compact and fast; excellent for quick reasoning tasks on low-end hardware |
| **Mistral** | Mistral AI | Balanced performance; strong instruction following and summarisation |
| **Llama3** | Meta | High-quality detailed outputs; best for complex prompts, but slower |

All models are pulled and served locally via Ollama — no internet connection required during benchmarking.

---

## 🏗 System Architecture

```
prompts/prompts.json
        │
        ▼
backend/run_benchmark.py          ← orchestrates the full benchmark loop
        │
        ├──► backend/benchmark_engine.py   ← calls Ollama, measures metrics
        │           │
        │           ├──► ai_models/ollama_interface.py  ← HTTP POST to Ollama API
        │           ├──► backend/token_metrics.py       ← token speed calculation
        │           └──► backend/answer_scorer.py       ← LLM-as-judge quality score
        │
        ▼
data/save_results.py              ← appends results to benchmark_results.csv
        │
        ▼
data/benchmark_results.csv        ← persistent results store
        │
        ▼
frontend/dashboard.py             ← Streamlit dashboard (reads CSV, renders charts)
```

---

## 🔄 Project Workflow

### Step-by-Step: From Prompt to Dashboard

**1. Prompts are loaded from JSON**
`run_benchmark.py` reads `prompts/prompts.json` at startup. Each entry contains a `category` and a `prompt` string. This gives the system structured, reproducible test cases across 5 domains.

**2. Benchmark loop starts**
For every combination of prompt category × model (5 categories × 3 models = **15 runs**), `benchmark_model()` is called.

**3. Prompt is sent to Ollama**
`ai_models/ollama_interface.py` sends an HTTP POST request to the Ollama API (`http://localhost:11434/api/generate`) with the model name, prompt, and `"stream": false`. Ollama returns the completed response as a single JSON payload.

**4. Performance metrics are recorded**
While the model generates a response, the engine captures:
- **Wall-clock time** using `time.perf_counter()`
- **CPU usage** using `psutil.cpu_percent()`
- **RAM usage** using `psutil.Process().memory_info().rss`

**5. Token speed is calculated**
`token_metrics.py` estimates the token count by splitting the response on whitespace, then divides by response time to get tokens per second.

**6. Quality score is assigned**
`answer_scorer.py` sends the original prompt and the model's response to **Phi-3** with a structured evaluation prompt. Phi-3 returns a score from 1 to 10 based on correctness, clarity, and completeness. The score is parsed and clamped to the valid range.

**7. Results are saved to CSV**
`save_results.py` collects the full metrics dictionary and appends it as a new row to `data/benchmark_results.csv`. If the file doesn't exist yet, it is created with headers.

**8. Dashboard reads and visualises**
`frontend/dashboard.py` reads the CSV with pandas on every load. The sidebar filters (model, category) dynamically slice the data. Plotly bar charts, a ranked leaderboard, a response comparison section, and a raw history table are all rendered from this filtered DataFrame.

![alt text](<Screenshot 2026-03-12 094141.png>)

---

## 📐 Detailed Benchmark Pipeline

```
benchmark_model(model_name, prompt, category)
    │
    ├── psutil.cpu_percent()         # prime CPU counter
    ├── time.perf_counter()          # start timer
    ├── run_model(model, prompt)     # POST to Ollama → response_text
    ├── time.perf_counter()          # stop timer
    │
    ├── response_time  = end - start
    ├── cpu_usage      = psutil.cpu_percent()
    ├── memory_usage   = process.memory_info().rss / 1024²
    ├── response_length= len(response_text)
    │
    ├── measure_token_speed(response_text, response_time)
    │       token_count        = len(response_text.split())
    │       tokens_per_second  = token_count / response_time
    │
    └── score_answer(prompt, response_text)  [via phi3]
            → quality_score  (int 1–10, or -1 on failure)
```

---

## 📊 Metrics Explained

| Metric | Description |
|---|---|
| **Response Time** | Total wall-clock seconds from sending the prompt to receiving the full response. Lower is better. |
| **CPU Usage** | Average CPU utilisation (%) of the system during inference. Reflects compute intensity. |
| **Memory Usage** | RSS memory (MB) consumed by the Python process at the time of response. |
| **Token Count** | Estimated number of tokens in the response (whitespace-split approximation). |
| **Tokens per Second** | Token count ÷ response time. Higher means faster generation throughput. |
| **Response Length** | Total character count of the generated response text. |
| **Quality Score** | LLM-as-judge score (1–10) assigned by Phi-3 based on correctness, clarity, and completeness. |

---

## 🗂 CSV Structure — `benchmark_results.csv`

Each row represents one benchmark run (one model, one prompt category):

| Column | Type | Description |
|---|---|---|
| `model` | string | Model name (e.g., `phi3`, `mistral`, `llama3`) |
| `category` | string | Prompt category (e.g., `Coding`, `Reasoning`) |
| `response_time` | float | Seconds taken to generate the response |
| `cpu_usage` | float | CPU usage % during inference |
| `memory_usage` | float | Process RAM usage in MB |
| `response_length` | int | Character count of the response |
| `token_count` | int | Estimated token count |
| `tokens_per_second` | float | Token generation speed |
| `quality_score` | int | LLM judge score (1–10, or -1 if scoring failed) |
| `response_text` | string | The full text generated by the model |

---

## 🖥️ Dashboard Features

![alt text](<Screenshot 2026-03-12 094223.png>)

| Section | Description |
|---|---|
| **KPI Cards** | Headline stats: Total Runs, Fastest Model, Best Quality, Highest Tok/s |
| **🏆 Model Leaderboard** | Models ranked by average quality score with medal icons |
| **⚡ Performance Metrics** | Avg response time and tokens/s bar charts via Plotly |
| **🖥️ Resource Usage** | CPU and RAM usage bar charts |
| **🎯 Quality Analysis** | Average quality score bar chart + per-model box plot |
| **💬 Model Responses** | Expandable response viewer per model with inline metrics |
| **🗂️ Full History** | Filterable raw data table for all recorded benchmark runs |
| **Sidebar Filters** | Filter by model and prompt category — all sections update live |

---

## 📁 Folder Structure

```
local-slm-benchmark/
│
├── ai_models/
│   └── ollama_interface.py      # Ollama HTTP API wrapper
│
├── backend/
│   ├── benchmark_engine.py      # Core benchmarking logic
│   ├── run_benchmark.py         # CLI benchmark runner
│   ├── token_metrics.py         # Token speed calculation
│   ├── answer_scorer.py         # LLM-as-judge quality scoring
│   └── test_models.py           # Smoke test script
│
├── data/
│   ├── save_results.py          # CSV persistence module
│   └── benchmark_results.csv   # Benchmark history (auto-generated)
│
├── frontend/
│   └── dashboard.py             # Streamlit dashboard
│
├── prompts/
│   └── prompts.json             # Benchmark prompt categories
│
├── screenshots/                 # Dashboard screenshots (add manually)
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation Guide

### Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com/download) installed and running
- Required models pulled locally

```bash
# Pull the models before running benchmarks
ollama pull phi3
ollama pull mistral
ollama pull llama3
```

### Setup

```bash
# 1. Clone the repository
git clone https://github.com/your-username/local-slm-benchmark.git
cd local-slm-benchmark

# 2. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt
```

### `requirements.txt`

```
requests
psutil
pandas
streamlit
plotly
ollama
```

---

## ▶️ How to Run the Project

### Start Ollama (required before any run)

```bash
ollama serve
```

### Run the CLI Benchmark

Benchmarks all models across all prompt categories and saves to CSV:

```bash
python backend/run_benchmark.py
```

### Launch the Dashboard

```bash
streamlit run frontend/dashboard.py
```

Open **http://localhost:8501** in your browser.

---

## 🔬 Example Benchmark Workflow

```
1. User opens dashboard at http://localhost:8501
2. User types a prompt in the sidebar: "Explain quantum computing."
3. User clicks ▶ Run Benchmark
4. System sends prompt to phi3, mistral, llama3 via Ollama API
5. Engine records response time, CPU, RAM, tokens/s for each model
6. phi3 scores each answer: quality_score = 7, 8, 9
7. Results appended to benchmark_results.csv
8. Dashboard reloads — leaderboard, charts, and responses update
```

![alt text](<Screenshot 2026-03-12 094303.png>)

---

## 🔮 Future Improvements

- [ ] Add more model support (Gemma, DeepSeek, CodeLlama)
- [ ] Multi-prompt averaging for statistically robust scores
- [ ] Export results as PDF report
- [ ] Automated scheduling for nightly benchmark runs
- [ ] Support for streaming responses and TTFT (Time to First Token) metric
- [ ] Deploy dashboard with Docker for portable sharing

---

## 🛠 Tech Stack

| Component | Technology |
|---|---|
| **Model serving** | [Ollama](https://ollama.com) |
| **Backend** | Python 3.10+ |
| **HTTP requests** | `requests` library |
| **System metrics** | `psutil` |
| **Data storage** | `pandas` + CSV |
| **Dashboard** | [Streamlit](https://streamlit.io) |
| **Charts** | [Plotly Express](https://plotly.com/python/plotly-express/) |
| **LLM judge** | Ollama Python SDK (`ollama`) |

### Component Roles

- **Ollama** — Serves all local LLMs via a REST API on `localhost:11434`. Acts as the inference backend, handling model loading, GPU/CPU allocation, and response generation.
- **Streamlit** — Builds the interactive web dashboard with zero boilerplate. Handles UI state, sidebar filters, and real-time chart rendering.
- **Pandas** — Reads, filters, groups, and aggregates `benchmark_results.csv` for leaderboard calculations and chart data preparation.
- **psutil** — Provides cross-platform access to live system metrics (CPU%, RAM) during inference, without modifying the model's execution environment.

---

## 👨‍💻 Author

Built with ❤️ as a local AI research and evaluation tool.

- **GitHub:** [your-username](https://github.com/your-username)
- **Project:** Local SLM Benchmark Dashboard
- **License:** MIT
