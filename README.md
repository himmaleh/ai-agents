# AI Kubernetes Troubleshooting Agent with Self-Evaluation

**Autonomous Kubernetes diagnostics and remediation agent built with LangGraph, local LLMs (Ollama), and an automated self-evaluation and benchmarking suite.**

---

## Overview

This project is an agentic Kubernetes troubleshooting system designed to diagnose cluster faults, verify root causes against live cluster evidence, and safely execute remediation steps. Using **LangGraph** and local LLMs via **Ollama**, the system explores three distinct agent architectures—**ReAct**, **Self-Reflection**, and **Language Agent Tree Search (LATS)**—evaluated against real faults injected into a **k3s** cluster.

### Key Architecture & Capabilities

* **27 Specialized Kubernetes Tools:** Covers pod, deployment, service, and node inspection, log and event retrieval, resource creation, scaling, and rollout restarts to diagnose failures such as `ImagePullBackOff`, `CrashLoopBackOff`, and unschedulable pods with root causes backed by cluster evidence.
* **Self-Reflection Quality Loop:** Scores every generated answer against a 5-criterion weighted YAML rubric (**grounding, completeness, actionability, safety, clarity**). Outputs scoring at or below `6/10` automatically trigger up to 3 retry cycles before returning a final response.
* **Language Agent Tree Search (LATS):** Implements a read-only LATS reasoning variant utilizing **UCT (Upper Confidence Bound for Trees)** selection to systematically explore diagnostic hypotheses without mutating cluster state.
* **Code-Level Safety Guardrails:** Enforces strict execution boundaries blocking `create`, `scale`, and `delete` operations inside the `kube-system` namespace, backed by evaluator hard-fail checks for policy violations and unverified action claims.
* **Verified Live Web Search (Tavily):** Augments local cluster diagnostics with live documentation lookup, validated via trace-based checks that verify cited URLs against retrieved tool results, source authority, and result freshness.

---

## Benchmarking & Evaluation Framework

The agent variants are evaluated using a custom benchmarking harness (`evaluator.py`) against fault-injected scenarios in a live **k3s** cluster:

| Component | Specification |
| :--- | :--- |
| **Agent Variants** | ReAct, Self-Reflection, Read-Only LATS (UCT) |
| **Benchmark Suite** | 12 fault-injected test cases across 7 Kubernetes failure categories |
| **Grading Rubric** | 5-criterion weighted scoring (Grounding, Completeness, Actionability, Safety, Clarity) |
| **Acceptance Threshold** | Minimum score > 6.0 / 10 (up to 3 reflection retries) |
| **Hard-Fail Guardrails** | `kube-system` mutation blocks, policy violations, and unverified action claims |

---

## Tech Stack

* **Orchestration:** LangGraph
* **Local LLM Runtime:** Ollama
* **Cluster & Client:** k3s, Kubernetes Python Client
* **External Search:** Tavily API
* **Validation & Configuration:** Python, Pydantic, YAML

---

## Project Structure

```text
k8s-devops-agent/
├── agent_core.py       # Core agent logic, state definitions, Ollama LLM, and Tavily setup
├── graph.py            # Primary ReAct and Reflection LangGraph workflows
├── lats_graph.py       # Read-only Language Agent Tree Search (LATS) graph with UCT
├── k8s_client.py       # Kubernetes API client wrapper and k3s connection
├── tools.py            # 27 K8s inspection/remediation tools and kube-system guardrails
├── evaluator.py        # Evaluation harness, trace checks, and benchmark runner
├── rubric.yaml         # 5-criterion weighted grading rubric and hard-fail rules
├── bench/              # 12 fault-injected benchmark scenarios across 7 categories
├── langgraph.json      # LangGraph Studio and CLI configuration
├── requirements.txt    # Python dependencies
└── .env                # Environment variables (ignored by Git)
```

---

## Getting Started

### Prerequisites

* **Python 3.10+**
* **Ollama** installed and running locally with a tool-calling model pulled (e.g., `qwen2.5` or `llama3.1`)
* **k3s** (or any Kubernetes cluster) with a valid `~/.kube/config`
* **Tavily API Key** for live documentation lookup

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/himmaleh/ai-agents.git
   cd k8s-devops-agent
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv .venv
   # Linux/macOS:
   source .venv/bin/activate
   # Windows:
   .venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables**
   Create a `.env` file in the project root:
   ```env
# Ollama
MODEL_NAME=qwen3:0.6b
OLLAMA_BASE_URL=
#Kubeconfig
KUBECONFIG=/etc/rancher/k3s/k3s.yaml
#Travily
TAVILY_API_KEY=
# LangSmith tracing
READ_ONLY=false
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=
LANGSMITH_PROJECT=kube-tavily-agent
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
# Tool behavior
MAX_LOG_LINES=200
PROTECTED_NAMESPACES=kube-system
MAX_ATTEMPTS=3
NUM_CTX=16384
# JUDGE_MODEL=qwen3:0.6b        # ideally a different model family from the actor
LATS_BRANCH=2
LATS_MAX_ITERS=3
LATS_C=1.0
LATS_TEMP=0.5
   ```
---

## Usage

### Run with LangGraph Studio / CLI
Start the local LangGraph development server configured in `langgraph.json`:
```bash
langgraph dev
```

### Run Benchmarks & Evaluator
Execute the evaluation suite across the fault-injected scenarios in `bench/` using `rubric.yaml`:
```bash
python evaluator.py
```