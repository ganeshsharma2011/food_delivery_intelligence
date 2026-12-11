# Script Purpose
Run the complete Part D support-assistant workflow: ticket classification, policy retrieval, grounded answers, safety and privacy guardrails, evaluation, and a readable report for later reuse in Part E.

# Input
- `data/tickets.csv`, `data/help_center.json`, and the existing `data/golden_set.json`.
- Eight new, manually checked out-of-scope questions and a human-score CSV template with no invented scores.
- The persistent policy index built by `scripts/partD_build_index.py`.
- Prompt files, reusable assistant configuration, and available local models or the blueprint's documented fallbacks.

# Processing Steps
1. Inspect ticket labels and data quality; select the same 100 seed-42 tickets for both prompt evaluations.
2. Create and run zero-shot and six-example few-shot classification prompts, ensuring example text is absent from the evaluation sample; report accuracy, invalid outputs, per-class scores, and confusion matrices.
3. Evaluate dense, BM25, reciprocal-rank-fusion hybrid, and cross-encoder retrieval on all 16 golden questions; calculate Hit Rate@3 and MRR, analyze failures, and select a retriever from measured results.
4. Check dense similarity before answer generation, sweep all six thresholds over golden and out-of-scope questions, select the best threshold with the specified tie rule, and save reusable configuration.
5. Run the assistant in harmful-content, prompt-injection, retrieval/refusal, answer-generation, and output-filtering order; prevent blocked or refused questions from reaching normal generation.
6. Evaluate injection, harmful-content, and output-filtering examples; score all 16 golden answers with the five-dimension judge and report component failures.
7. Compare eight genuine human accuracy scores only when supplied; otherwise clearly mark manual evaluation as pending.
8. Generate the complete Markdown report from measured results and print stage completion and key metrics.

# Expected Output
- A reproducible Part D evaluation report with actual metrics, tables, failure analyses, selected retriever, threshold, and documented fallbacks.
- Reusable assistant and retrieval configuration for Part E.
- A pending human-evaluation status until the project owner enters eight genuine scores.
- No changes to completed Part A, Part B, or Part C outputs, and no Git commit or push.

# Functions Plan
- `inspect_tickets`: validate ticket fields and summarize actual labels and missing values.
- `evaluate_triage`: compare the two prompt strategies on the shared 100-ticket sample.
- `evaluate_retrievers`: measure all four retrieval strategies on the golden set.
- `select_retriever`: choose using Hit Rate@3, MRR, and the simpler-method tie rule.
- `sweep_thresholds`: calculate in-scope, out-of-scope, and combined behavior for all thresholds.
- `evaluate_guardrails`: measure injection, harmful-content, and output-filtering behavior.
- `evaluate_answers`: generate and judge golden-set answers, then check available human scores.
- `build_report`: format actual results into the required report sections and tables.
- `main`: coordinate stages, save reusable configuration, and write the report.

# Mermaid Flowchart
```mermaid
flowchart TD
    A[Inspect data and load reusable resources] --> B[Evaluate zero-shot and few-shot triage]
    A --> C[Evaluate four retrievers on golden questions]
    C --> D[Select retriever and sweep refusal thresholds]
    D --> E[Save reusable assistant configuration]
    E --> F[Run input, harmful-content, and output guardrail checks]
    F --> G[Generate and judge golden-set answers]
    G --> H[Compare human scores when genuinely supplied]
    B --> I[Build measured evaluation report]
    C --> I
    D --> I
    F --> I
    G --> I
    H --> I
```
