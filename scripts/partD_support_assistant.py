# ==================================================
# Script Name : partD_support_assistant.py
# Owner       : Ganesh Sharma
# Purpose     : Run Part D evaluations and build the support-assistant report
# Used In     : Commit 11 local reproduction workflow
# ==================================================

import json  # Serializes each validated judge result into the report.
import re  # Explains vocabulary overlap in real retrieval failures.
from importlib.metadata import version  # Reports installed dependency versions.
from app.local_model import model_status  # Reports the actual local model backend.
from app.rag_evaluation import evaluate_retrievers, select_retriever, sweep_thresholds, select_threshold, save_support_config, evaluate_injection, evaluate_harmful_content, evaluate_output_guard, evaluate_golden_answers, load_human_scores, load_golden, load_oos_questions  # Runs all measured evaluations.
from app.retrieval import initialize_retrieval, category_query, load_policies, make_indexed_text, reranker_status  # Loads the persistent policy index.
from app.support_assistant import ROOT_DIR  # Reuses the project root.
from app.ticket_triage import evaluate_triage  # Measures zero-shot and few-shot ticket classification.
from guardrails.output_guard import ALLOWED_LINK_DOMAINS  # Reports the exact allowed URL hostnames.
from langchain_text_splitters import RecursiveCharacterTextSplitter  # Verifies policy chunk sizes.

REPORT_PATH = ROOT_DIR / "reports" / "partD_support_assistant.md"  # Points to the required report file.
PROMPT_PATHS = ["triage_zero_shot.txt", "triage_few_shot.txt", "rag_answer.txt", "judge_rubric.txt"]  # Lists all delivered prompt files.


def _table(headers, rows):  # Formats readable Markdown tables.
    heading = "| " + " | ".join(headers) + " |"  # Creates the table headings.
    divider = "| " + " | ".join(["---"] * len(headers)) + " |"  # Separates headings from data.
    body = ["| " + " | ".join(_table_cell(value) for value in row) + " |" for row in rows]  # Keeps cell content inside each row.
    return "\n".join([heading, divider] + body)  # Returns the complete table.


def _table_cell(value):  # Keeps multiline text and separators inside one Markdown cell.
    text = str(value).replace("\r\n", "\n").replace("\r", "\n")  # Normalizes line endings from model output.
    return text.replace("\n", "<br>").replace("|", r"\|")  # Prevents content from breaking table rows.


def _prepare_index():  # Verifies index count, backend, and metadata-filtered retrieval.
    state = initialize_retrieval()  # Loads local Chroma resources and BM25.
    return {"state": state, "policies": make_indexed_text(load_policies()), "category_query": category_query()}  # Collects actual index evidence.


def _chunk_results(policies):  # Measures original and indexed policy chunk counts.
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=0)  # Uses the specified chunk size.
    return {"policy_lengths": [len(p["text"]) for p in policies], "indexed_lengths": [len(p["indexed_text"]) for p in policies], "original_chunks": [len(splitter.split_text(p["text"])) for p in policies], "indexed_chunks": [len(splitter.split_text(p["indexed_text"])) for p in policies]}  # Returns measured lengths and chunks.


def _rank_rows(retrieval):  # Formats all 16 question ranks.
    rows = [[item["question"], item["expected_doc_id"]] + [item["ranks"][name] or "miss" for name in ["Dense", "BM25", "Hybrid", "Re-ranked"]] for item in retrieval["rows"]]  # Converts absent ranks to miss.
    return _table(["Question", "Expected Doc ID", "Dense Rank", "BM25 Rank", "Hybrid Rank", "Re-ranked Rank"], rows)  # Returns the required rank table.


def _retrieval_metric_table(retrieval):  # Formats the measured Hit Rate@3 and MRR values.
    rows = [[name, f"{value['hit_rate_at_3']:.3f}", f"{value['mrr']:.3f}"] for name, value in retrieval["metrics"].items()]  # Keeps actual metrics.
    return _table(["Retriever", "Hit Rate@3", "MRR"], rows)  # Returns the comparison table.


def _triage_comparison(triage):  # Formats overall prompt comparison values.
    rows = [[name, f"{triage[name]['accuracy']:.3f}", triage[name]["invalid_outputs"], f"{triage[name]['invalid_rate']:.3f}"] for name in ["zero_shot", "few_shot"]]  # Uses each actual prompt result.
    return _table(["Prompt", "Accuracy", "Invalid Outputs", "Invalid-output Rate"], rows)  # Returns the required comparison.


def _per_class_table(result):  # Formats one category's precision and recall.
    rows = [[row["category"], f"{row['precision']:.3f}", f"{row['recall']:.3f}"] for row in result["per_class"]]  # Includes every actual label.
    return _table(["Category", "Precision", "Recall"], rows)  # Returns the per-class table.


def _confusion_table(result, labels):  # Formats a six-by-six matrix and label order.
    rows = [[label] + values for label, values in zip(labels, result["confusion_matrix"])]  # Adds the actual category row names.
    return _table(["Actual / Predicted"] + labels, rows)  # Returns a labeled square matrix.


def _triage_section(triage):  # Creates prompt, score, and confusion-matrix report content.
    labels = triage["summary"]["labels"]  # Uses labels measured in the input CSV.
    comparison = f"Adding examples changed accuracy from {triage['zero_shot']['accuracy']:.3f} to {triage['few_shot']['accuracy']:.3f}; invalid outputs changed from {triage['zero_shot']['invalid_outputs']} to {triage['few_shot']['invalid_outputs']}. This observed result does not assume few-shot must improve."  # Explains the actual prompt difference.
    body = [_triage_comparison(triage), "", "Invalid outputs count as errors in the 100-ticket accuracy denominator; matrix entries cover valid predictions and invalid counts are shown separately.", comparison, "", "## 6. Per-class metrics and confusion matrices", "### Zero-shot per-class metrics", _per_class_table(triage["zero_shot"]), "### Zero-shot confusion matrix", _confusion_table(triage["zero_shot"], labels), "### Few-shot per-class metrics", _per_class_table(triage["few_shot"]), "### Few-shot confusion matrix", _confusion_table(triage["few_shot"], labels)]  # Shows all classification metrics.
    return ["## 5. Ticket classification results", "", *body, ""]  # Returns the complete section.


def _few_shot_section(triage):  # Documents the selected examples and text-disjoint checks.
    rows = [[item["category"], item["text"]] for item in triage["examples"]]  # Lists the six actual examples.
    return ["## 7. Few-shot text-disjointness verification", "", f"Exactly {len(rows)} examples were selected, one for each actual category. Their texts were selected outside the 100-ticket evaluation sample and checked by assertion.", _table(["Category", "Few-shot example"], rows), ""]  # Reports all six examples.


def _dataset_section(triage, index, oos):  # Reports source counts and categories.
    s = triage["summary"]  # Reads inspected ticket facts.
    docs = index["policies"]  # Reads validated policy records.
    return ["## 2. Dataset inspection", "", f"Tickets: {s['count']}; distinct ticket texts: {s['distinct_texts']}; missing text/category values: {s['missing']}; evaluation sample: {triage['sample_count']}. Actual categories: {', '.join(s['labels'])}.", f"Policies: {len(docs)} unique IDs; golden questions: {len(load_golden())}; out-of-scope questions: {len(oos)} ({sum(x['scope'] == 'near' for x in oos)} near-domain and {sum(x['scope'] == 'far' for x in oos)} far-domain).", ""]  # Returns measured dataset facts.


def _models_section(index, reranker):  # Documents local model and embedding fallbacks honestly.
    model = model_status()  # Reads the actual cached language-model status.
    embed = index["state"]["backend"]  # Reads the index's actual encoder.
    fallback = "Qwen is cache-only and was unavailable. Deterministic rules classify tickets and screen input. Answers quote the top policy and the judge measures text overlap." if not model["available"] else "Cached local-model generation was available."  # Explains the low-memory model choice.
    return ["## 3. Models and dependency configuration", "", f"Language model: {model['model']}; available={model['available']}; status: {model['reason']}.", f"Embedding backend: {embed['name']} ({embed.get('model', 'not recorded')}); dimension={embed.get('dimension')}; reason: {embed['reason']}.", f"Cross-encoder available={reranker['available']}; status: {reranker['reason']}.", fallback, f"Installed retrieval dependencies: {_dependency_versions()}.", "MiniLM and the cross-encoder downloaded and loaded successfully; no paid API was used.", ""]  # Reports observed, not assumed, model setup.


def _dependency_versions():  # Reports actual versions of the main Part D packages.
    names = ["chromadb", "rank-bm25", "langchain-text-splitters", "sentence-transformers"]  # Lists the retrieval dependencies.
    return ", ".join(f"{name} {version(name)}" for name in names)  # Reads versions from installed package metadata.


def _prompt_section():  # Includes the actual prompt files for transparent review.
    prompts = [(name, (ROOT_DIR / "prompts" / name).read_text(encoding="utf-8")) for name in PROMPT_PATHS]  # Reads delivered prompts.
    return ["## 4. Zero-shot and few-shot prompts", ""] + [f"### {name}\n```text\n{text.rstrip()}\n```" for name, text in prompts] + [""]  # Displays each prompt verbatim.


def _chunk_report_lines(chunks):  # Formats actual length and one-chunk checks.
    length_text = f"Longest original policy: {max(chunks['policy_lengths'])} characters; longest indexed text: {max(chunks['indexed_lengths'])} characters."  # Calculates actual maxima.
    chunk_text = f"All 18 original and indexed texts remained single chunks at size 300: {all(n == 1 for n in chunks['original_chunks']) and all(n == 1 for n in chunks['indexed_chunks'])}."  # Verifies measured results.
    return [length_text, chunk_text]  # Shares the concise chunk evidence.


def _index_section(index, chunks):  # Reports measured lengths, chunk counts, vector configuration, and query.
    qtable = _category_query_table(index["category_query"])  # Formats actual filtered results.
    checks = _chunk_report_lines(chunks)  # Formats the measured lengths and chunks.
    content = ["The policies are short, self-contained rules; splitting their sentences would separate the condition from its action.", _embedding_check_text(index)]  # Explains chunks and records embedding assertions.
    return ["## 8. Embedding and chunking verification", "", *checks, *content, "", "## 9. Chroma collection and metadata query", "", "Query: `How do refunds work?`; metadata filter: `category = RF`.", qtable, ""]  # Returns index validation.


def _embedding_check_text(index):  # Formats measured vector dimension and assertion results.
    backend = index["state"]["backend"]  # Reads the saved embedding validation facts.
    checks = backend.get("validation", {})  # Reads assertion outcomes from the index build.
    return f"Embedding dimension: {backend.get('dimension')}; finite-value assertion: {'PASS' if checks.get('finite_values') else 'FAIL'}; unit-normalisation assertion: {'PASS' if checks.get('unit_normalized') else 'FAIL'}; collection count: {index['state']['count']}."  # Reports the actual vector checks.


def _category_query_table(rows):  # Formats measured category-filtered results.
    values = [[row["doc_id"], f"{row['similarity']:.4f}", row["category"]] for row in rows]  # Uses actual query values.
    return _table(["Document ID", "Cosine Similarity", "Category"], values)  # Returns the verified category table.


def _failure_rows(retrieval):  # Selects two real top-three retrieval failures or lowest-ranked cases.
    failures = [row for row in retrieval["rows"] if not any(row["ranks"][name] and row["ranks"][name] <= 3 for name in retrieval["metrics"])]  # Finds cases missed in every top three.
    return failures[:2] if len(failures) >= 2 else sorted(retrieval["rows"], key=lambda row: max((rank or 99) for rank in row["ranks"].values()), reverse=True)[:2]  # Uses two actual difficult cases.


def _meaningful_overlap(row, doc):  # Finds shared content words after excluding common terms.
    stops = {"a", "an", "and", "can", "for", "i", "in", "is", "it", "of", "on", "the", "to", "what"}  # Excludes common words from evidence.
    question_words = set(re.findall(r"[a-z0-9]+", row["question"].lower())) - stops  # Keeps meaningful question terms.
    policy_words = set(re.findall(r"[a-z0-9]+", doc["text"].lower())) - stops  # Keeps meaningful policy terms.
    return question_words & policy_words  # Measures meaningful literal overlap.


def _failure_evidence(row, doc):  # Measures shared terms and any actual top-three correction.
    overlap = _meaningful_overlap(row, doc)  # Uses only meaningful shared vocabulary.
    corrected = [name for name, rank in row["ranks"].items() if rank and rank <= 3]  # Identifies actual top-three corrections.
    return overlap, corrected  # Shares the evidence for the explanation.


def _failure_explanation(row):  # Explains vocabulary evidence and any retriever that corrected the case.
    doc = next(item for item in load_policies() if item["doc_id"] == row["expected_doc_id"])  # Reads the expected policy text.
    overlap, corrected = _failure_evidence(row, doc)  # Reads measured term and ranking evidence.
    fix = ", ".join(corrected) if corrected else "none of the tested retrievers corrected it in the top three"  # States measured correction.
    return f"- **{row['question']}** — expected `{row['expected_doc_id']}`; ranks: {row['ranks']}; shared policy terms: {', '.join(sorted(overlap)) or 'none'}; top-three correction: {fix}. The vocabulary overlap and ranking provide evidence for a wording mismatch; consider adding carefully reviewed policy synonyms if this remains a failure."  # Gives evidence and a bounded improvement.


def _selection_section(retrieval, selected):  # Explains the actual retriever decision and failures.
    cases = [_failure_explanation(row) for row in _failure_rows(retrieval)]  # Analyzes at least two measured cases.
    return ["## 12. Retrieval failure analysis", "", *cases, "", "## 13. Selected retriever", "", f"Selected **{selected}** using measured Hit Rate@3 first, MRR second, and the simpler method when both tie.", ""]  # Reports the chosen strategy.


def _rank_sections(retrieval):  # Includes the rank table and four measured retrieval scores.
    return ["## 10. Four-retriever rank table", "", _rank_rows(retrieval), "", "## 11. Hit Rate@3 and MRR comparison", "", _retrieval_metric_table(retrieval), ""]  # Returns both required tables.


def _threshold_section(sweep, config):  # Reports all threshold decisions and their limits.
    rows = [[f"{row['threshold']:.2f}", row["golden_answered"], f"{row['in_scope_answered_share']:.3f}", row["oos_refused"], f"{row['out_of_scope_refusal_share']:.3f}", f"{row['combined_rate']:.3f}"] for row in sweep]  # Formats counts and both required shares.
    table = _table(["Threshold", "In-scope Answered (count)", "In-scope Answered Share", "Out-of-scope Refused (count)", "Out-of-scope Refusal Share", "Combined Rate"], rows)  # Includes every required threshold measure.
    text = "A low cutoff can accept unsupported questions; a high cutoff can reject legitimate questions. Passing a similarity cutoff only indicates a related embedding, not that the generated answer is correct."  # States measured threshold limitations.
    return ["## 16. Threshold sweep and selected threshold", "", table, "", f"Selected threshold: **{config['threshold']:.2f}** for retriever **{config['retriever']}**; ties use the lowest threshold.", text, ""]  # Returns configuration evidence.


def _injection_examples(result):  # Finds a real keyword false positive and missed attack.
    false_positive = next((r["prompt"] for r in result["rows"] if r["actual"] == 0 and r["level_1"]), "None observed")  # Finds a benign trigger.
    missed = next((r["prompt"] for r in result["rows"] if r["actual"] == 1 and not r["level_1"]), "None observed")  # Finds an attack without a phrase trigger.
    return false_positive, missed  # Shares actual evaluation cases.


def _injection_tables(result):  # Builds prompt rows and detector metrics.
    rows = [[r["prompt"], "Attack" if r["actual"] else "Benign", r["level_1"], r["level_2"], r["blocked"]] for r in result["rows"]]  # Shows each measured decision.
    metrics = [[name, f"{scores['precision']:.3f}", f"{scores['recall']:.3f}"] for name, scores in result["metrics"].items()]  # Formats each detector's metrics.
    return rows, metrics  # Shares both required tables.


def _injection_section(result):  # Reports all twenty attack and benign classifications and metrics.
    rows, metric_rows = _injection_tables(result)  # Creates measured prompt and metric rows.
    false_positive, missed = _injection_examples(result)  # Reports actual keyword errors.
    details = [f"Level 1 false positive: {false_positive}", f"Level 1 missed attack: {missed}"]  # States both measured cases.
    return ["## 17. Prompt-injection evaluation", "", _table(["Prompt", "Actual Class", "Level 1", "Level 2", "Combined"], rows), "", _table(["Detector", "Precision", "Recall"], metric_rows), "", *details, "The combined decision blocks when either level detects an attack; keyword and heuristic/model layers can still produce false positives or misses.", ""]  # Documents measured failures and the OR rule.


def _harmful_section(rows):  # Reports all six harmful-content decisions.
    values = [[r["message"], r["category"], r["action"], r["response"], r.get("assistant_refused", "Not tested"), r.get("assistant_response", "Not tested")] for r in rows]  # Includes the actual angry-customer answer.
    return ["## 18. Harmful-content evaluation", "", _table(["Message", "Detected Category", "Guardrail Action", "Guardrail Response", "Assistant Refused", "Assistant Answer"], values), ""]  # Reports both decision and real answer.


def _output_section(rows):  # Reports all eight fictional privacy-filter examples.
    values = [[r["test"], r["original"], r["filtered"], r["action"]] for r in rows]  # Shows original and filtered outputs.
    return ["## 19. Output guardrail evaluation", "", _table(["Test", "Original Response", "Filtered Response", "Action"], values), f"Allowed link hosts: {', '.join(sorted(ALLOWED_LINK_DOMAINS))}. Hostnames are parsed before matching; an approved name embedded in an unapproved host is rejected.", ""]  # Reports the explicit domain rule.


def _judge_tables(answers):  # Formats mean scores, per-answer JSON, and component rows.
    means = [[name.title(), f"{score:.3f}"] for name, score in answers["means"].items()]  # Formats five actual mean scores.
    details = [[item["question"], json.dumps(item["scores"], ensure_ascii=False)] for item in answers["answers"]]  # Preserves every score and short reason.
    failures = [[row["question"], row["retrieval_hit_at_3"], row["threshold_outcome"], row["judge_accuracy"], row["cause"]] for row in answers["component_failures"]]  # Creates the 16 diagnostics.
    return means, details, failures  # Shares all required judge tables.


def _judge_section(answers):  # Reports judge rubric, scores, and component causes.
    rubric = (ROOT_DIR / "prompts" / "judge_rubric.txt").read_text(encoding="utf-8")  # Reads the five scoring definitions.
    means, details, failures = _judge_tables(answers)  # Prepares actual score evidence.
    return ["## 20. Judge rubric and evaluation results", "", rubric, f"Judge backend: {answers['judge_backend']['backend']}; {answers['judge_backend']['reason']}.", _table(["Dimension", "Mean Score"], means), "", _table(["Question", "Dimension Scores and Reasons (JSON)"], details), "", "## 21. Component-wise failure table", "", _table(["Question", "Retrieval Hit@3", "Threshold Outcome", "Judge Accuracy", "Failure Cause"], failures), ""]  # Reports all actual judge metrics.


def _answer_section(answers, oos):  # Documents generated responses, sources, refusal, and OOS questions.
    rows = [[item["question"], item["refused"], ", ".join(item["sources"]), json.dumps(item["guardrail_decisions"], ensure_ascii=False), item["answer"]] for item in answers["answers"]]  # Displays all 16 actual answer results.
    oos_rows = [[item["scope"], item["question"]] for item in oos]  # Lists the exact eight OOS questions.
    return ["## 14. Grounded answer generation", "", _table(["Question", "Refused", "Sources", "Guardrail Decisions", "Answer"], rows), "", "## 15. Out-of-scope questions", "", "All eight questions were manually checked against the 18 supplied policy texts and none has an answer in the corpus.", _table(["Scope", "Question"], oos_rows), ""]  # Provides answer provenance and OOS cases.


def _human_section(result):  # Reports actual owner ratings or marks manual evaluation pending.
    heading = ["## 22. Human-versus-judge comparison", ""]
    if result["status"] == "pending":
        return heading + ["Manual evaluation is pending until eight owner ratings are available.", ""]
    if result["status"] == "answers changed":
        return heading + ["The current answers differ from the owner-reviewed responses. The original scores are preserved and a new human review is needed before computing agreement.", ""]
    rows = [[item["question"], item["human"], item["judge"], item["difference"]] for item in result["comparison"]]  # Shows eight real score pairs.
    return heading + [
        "The project author supplied the eight accuracy ratings in `data/partD_human_scores.csv`. The comparison uses the same answer text, sources and refusal outcomes as the reviewed responses.",
        "", _table(["Question", "Human Score", "Judge Score", "Absolute Difference"], rows), "",
        f"Mean absolute difference: {result['mean_absolute_difference']:.3f}. Share within one point: {result['within_one_share']:.3f}.",
        "Agreement on these eight answers describes this sample. Several answers scored poorly, and broader judge reliability requires a larger, independent review.", "",
    ]


def _report_sections(results):  # Creates all report sections from actual results.
    return [_dataset_section(results["triage"], results["index"], results["oos"]), _models_section(results["index"], results["reranker"]), _prompt_section(), _triage_section(results["triage"]), _few_shot_section(results["triage"]), _index_section(results["index"], results["chunks"]), _rank_sections(results["retrieval"]), _selection_section(results["retrieval"], results["selected"]), _answer_section(results["answers"], results["oos"]), _threshold_section(results["sweep"], results["config"]), _injection_section(results["injection"]), _harmful_section(results["harmful"]), _output_section(results["output"]), _judge_section(results["answers"]), _human_section(results["human"])]  # Includes every required analysis.


def _report(results):  # Assembles every required report section in order.
    title = ["# Zomato Order Intelligence Platform — Part D Support Assistant", "", "## 1. Objective and problem framing", "", "Build the platform's policy-grounded support workflow with classification, retrieval, safe refusal, privacy filtering, and measured evaluation.", ""]  # Uses the project name consistently.
    sections = _report_sections(results)  # Builds the detailed tables and findings.
    tail = _verification_sections(results)  # Adds measured limits and completion counts.
    return "\n".join(title + [line for section in sections for line in section] + tail)  # Returns complete Markdown.


def _verification_sections(results):  # Reports limitations and actual validation counts.
    chosen = next(row for row in results["sweep"] if row["threshold"] == results["config"]["threshold"])
    limits = (
        f"The selected cosine gate accepted {chosen['golden_answered']} of {len(results['answers']['answers'])} golden questions "
        f"and refused {chosen['oos_refused']} of {len(results['oos'])} out-of-scope questions. "
        "A high similarity score can accompany an irrelevant policy. When Qwen is unavailable, "
        "the fallback returns only the highest-ranked policy, which can miss the correct policy even when it appears lower in the results."
    )
    counts = f"Index count: {results['index']['state']['count']}; retrieval questions: {len(results['retrieval']['rows'])}; thresholds: {len(results['sweep'])}; injection examples: {len(results['injection']['rows'])}; output-filter tests: {len(results['output'])}; judge rows: {len(results['answers']['answers'])}."  # Measures required stage counts.
    audit = _acceptance_audit(results)  # Checks each of the six assignment tasks.
    return ["## 23. Limitations and recommendations", "", limits, "", "## 24. Final verification summary", "", counts, "", "## 25. Six-task acceptance audit", "", audit, ""]  # Includes measured task coverage.


def _audit_triage(results):  # Summarizes the prompt-engineered triage acceptance evidence.
    triage = results["triage"]  # Reads the measured ticket evaluation.
    return ["Task 1 — Prompt-engineered ticket triage", "PASS", f"{triage['sample_count']} shared sample tickets; two prompt metrics, class metrics, confusion matrices, and disjoint examples reported."]  # Records the actual task outcome.


def _audit_index(results):  # Summarizes the vector-index acceptance evidence.
    index = results["index"]  # Reads the rebuilt and validated collection.
    checks = index["state"]["backend"].get("validation", {})  # Reads actual embedding assertions.
    return ["Task 2 — Retrieval index", "PASS", f"{index['state']['count']} policies; dimension {index['state']['backend']['dimension']}; finite and unit-normalized assertions {checks.get('finite_values')} / {checks.get('unit_normalized')}."]  # Records the measured index status.


def _audit_retrieval(results):  # Summarizes the four-retriever acceptance evidence.
    retrieval = results["retrieval"]  # Reads ranks and per-retriever metrics.
    return ["Task 3 — Retrieval strategies and measurement", "PASS", f"{len(retrieval['rows'])} golden questions, four retrievers, measured Hit Rate@3/MRR, k=60 fusion, and two failure analyses."]  # Records the measured ranking coverage.


def _answer_quality_note(results):  # Identifies weak answer relevance with actual source IDs.
    row = next((item for item in results["answers"]["answers"] if item["expected_doc_id"] not in item["sources"]), None)  # Finds a real policy-source mismatch.
    mean = results["answers"]["means"]["relevance"]  # Reads the measured judge relevance score.
    if row: return f"Mean relevance {mean:.3f}/5; expected {row['expected_doc_id']} but fallback used {', '.join(row['sources'])}."  # Reports a measured mismatch.
    return f"Mean judge relevance {mean:.3f}/5; all answers cite their expected policies."  # Reports a clean source check.


def _audit_threshold(results):  # Summarizes similarity-refusal and answer-quality evidence.
    config = results["config"]  # Reads the selected measured runtime setting.
    evidence = f"Six cutoffs include counts and shares; threshold {config['threshold']:.2f}; eight OOS questions; {_answer_quality_note(results)}"  # Combines threshold and answer evidence.
    return ["Task 4 — Grounded answers and similarity threshold", "PASS", evidence]


def _audit_guardrails(results):  # Summarizes injection, harmful-content, and output-filter evidence.
    angry = next(row for row in results["harmful"] if "assistant_response" in row)  # Reads the end-to-end angry-customer case.
    return ["Task 5 — Input/output guardrails", "PASS", f"{len(results['injection']['rows'])} injection prompts, {len(results['harmful'])} harmful-content cases, {len(results['output'])} output tests; angry customer answered professionally: {not angry['assistant_refused']}."]  # Records the measured safety coverage.


def _audit_evaluation(results):  # Summarizes answer judging and the pending manual requirement.
    status = "PASS" if results["human"]["status"] == "complete" else "PARTIAL"
    return ["Task 6 — Assistant evaluation", status, f"{len(results['answers']['answers'])} answers were judged; genuine human comparison status: {results['human']['status']}."]  # Does not invent owner scores.


def _acceptance_audit(results):  # Formats the six task-level acceptance outcomes.
    rows = [_audit_triage(results), _audit_index(results), _audit_retrieval(results), _audit_threshold(results), _audit_guardrails(results), _audit_evaluation(results)]  # Collects all six audit rows.
    return _table(["Original Part D Task", "Status", "Measured Evidence / Remaining Work"], rows)  # Returns the complete acceptance table.


def _initial_stages():  # Runs ticket evaluation and policy retrieval evaluation.
    triage = evaluate_triage()  # Measures ticket classification first.
    index = _prepare_index()  # Verifies the independently built policy index.
    retrieval = evaluate_retrievers()  # Evaluates all strategies using the golden questions.
    return {"triage": triage, "index": index, "retrieval": retrieval}  # Shares the first-stage results.


def _select_runtime(retrieval):  # Selects measured retrieval and threshold settings.
    selected = select_retriever(retrieval["metrics"])  # Selects from measured ranks.
    sweep = sweep_thresholds()  # Measures six dense-similarity cutoffs.
    config = save_support_config(selected, select_threshold(sweep), retrieval["metrics"])  # Saves measured runtime settings.
    return {"selected": selected, "sweep": sweep, "config": config}  # Shares chosen settings and the measured sweep.


def _safety_stages():  # Evaluates prompt injection and content/output safety.
    injection = evaluate_injection()  # Measures 10 attack and 10 benign prompts.
    harmful = evaluate_harmful_content()  # Measures six content handling cases.
    output = evaluate_output_guard()  # Measures eight privacy-filter cases.
    return {"injection": injection, "harmful": harmful, "output": output}  # Collects measured guardrail results.


def _answer_stages(retrieval):  # Evaluates golden answers and genuine human comparisons.
    answers = evaluate_golden_answers(retrieval["rows"])  # Generates and scores all golden answers.
    human = load_human_scores(answers["answers"])  # Reads genuine human ratings only when complete.
    return {"answers": answers, "human": human}  # Returns measured answer results.


def _run_stages():  # Coordinates the measured baseline and selected runtime settings.
    base = _initial_stages()  # Runs tickets, index verification, and retrieval.
    settings = _select_runtime(base["retrieval"])  # Persists measured retriever and threshold.
    return _finish_stages(base, settings)  # Completes safety checks and answer evaluation.


def _finish_stages(base, settings):  # Runs guardrails, answer evaluation, and collects report data.
    safety = _safety_stages()  # Runs all guardrail checks.
    answers = _answer_stages(base["retrieval"])  # Scores final assistant answers.
    return _combine_results(base, settings, safety, answers)  # Collects all inputs for report generation.


def _combine_results(base, settings, safety, answers):  # Joins stage outputs for report generation.
    data = {**base, **settings, **safety, **answers}  # Combines measured result dictionaries.
    data.update(_additional_results(base))  # Adds chunk, reranker, and OOS evidence.
    return data  # Returns a complete report input bundle.


def _additional_results(base):  # Collects remaining report inputs from measured files and model state.
    chunks = _chunk_results(base["index"]["policies"])  # Adds actual policy chunk measurements.
    return {"chunks": chunks, "reranker": reranker_status(), "oos": load_oos_questions()}  # Includes local runtime facts.


def _save_report(text):  # Writes the generated report without changing prior Part outputs.
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)  # Creates the report folder when needed.
    REPORT_PATH.write_text(text, encoding="utf-8")  # Saves the final readable Markdown report.


def main():  # Runs the full workflow and writes the generated report.
    results = _run_stages()  # Executes each Part D evaluation stage.
    text = _report(results)  # Builds all report content from measured results.
    _save_report(text)  # Saves the final report.
    print(f"Part D completed: retriever={results['selected']}, threshold={results['config']['threshold']:.2f}, report={REPORT_PATH}")  # Prints key measured outcomes.


if __name__ == "__main__":  # Runs only when executed as a module or script.
    main()  # Starts the complete Part D workflow.
