# Auto Tagging Support Tickets Using Large Language Models (LLMs)

This repository contains an automated text classification pipeline built in Python to categorize free-text customer support tickets into structured metadata tags. The project focuses on prompt engineering methodologies, evaluating the performance trade-offs between **Zero-Shot Learning** and **Few-Shot Learning**, while structuring the output to yield the top 3 most probable tags with their associated confidence levels.

## 🚀 Objective
Given a dataset of unstructured, free-text customer support tickets, the goal is to:
1. Orchestrate a processing pipeline using a Large Language Model API (e.g., OpenAI's `gpt-4o-mini`).
2. Design deterministic JSON output models ensuring the model extracts exactly the **Top 3 tags** matching a predefined taxonomy.
3. Compare performance baselines between **Zero-Shot** and **Few-Shot** prompting contexts.

---

## 🛠️ Tech Stack & Requirements

The project utilizes the following core Python libraries:

*   **`openai`**: Core SDK used to interact with generative language models.
*   **`instructor`**: Wraps the OpenAI client to enforce strict, data-validated structural constraints on model responses.
*   **`pydantic`**: Validates the output schema, converting raw LLM text into strictly typed Python objects.
*   **`pandas`**: Handles dataset manipulation, tokenization handling, and batch evaluation.
*   **`python-dotenv`**: Securely manages environment variables and API tokens.

---

## 📁 Repository Structure

```text
ticket-tagger/
│
├── data/
│   ├── support_tickets.csv      # Source dataset (Free-text support tickets)
│   └── evaluation_results.csv   # Model outputs comparing Zero-Shot vs Few-Shot
│
├── .env.example                 # Template for setting up environment credentials
├── .gitignore                   # Standard file to ignore virtual envs and .env file
├── requirements.txt             # List of mandatory Python dependencies
├── main.py                      # Main executable engine orchestrating the pipeline
└── README.md                    # Project documentation
