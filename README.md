# Food Delivery Intelligence Platform

This repository contains the food-delivery analytics project and its reproducible Part D support-assistant workflow.

## Part D: Support assistant

Use the project virtual environment and run these commands from the repository root:

```powershell
python -m pip install -r requirements.txt
python -m scripts.partD_build_index
python -m scripts.partD_support_assistant
```

The index is stored locally in `chroma_store/`, which is intentionally excluded from Git. MiniLM and the cross-encoder are downloaded from their public model repositories if missing, then cached locally; no paid API is used.

If a recommended model is not already available locally, the documented fallbacks are:

- Ticket triage: deterministic category-keyword scoring, with few-shot examples used as additional text evidence.
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2`; use normalized TF-IDF vectors and cosine search if it cannot be downloaded or run.
- Cross-encoder: `cross-encoder/ms-marco-MiniLM-L-6-v2`; retain the hybrid ranking and report no reranking if it cannot be downloaded or run.
- Answer generation: return the retrieved policy text with its source ID.
- Injection classifier: use a separate deterministic intent-pattern check.
- Answer judge: use a deterministic text-overlap rubric with a score and reason.

The report records which backends actually ran and why a fallback was selected.

`Qwen/Qwen2.5-0.5B-Instruct` remains cache-only. On the recorded Part D run, available free RAM was 645 MB, below the assignment's 4 GB guidance, so the deterministic triage, answer, security, and judge fallbacks were retained instead of loading Qwen.

Manual answer evaluation requires eight genuine human scores in `data/partD_human_scores.csv`; the workflow reports that stage as pending until those scores are entered.
