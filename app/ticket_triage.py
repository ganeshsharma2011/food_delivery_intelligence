# ==================================================
# Script Name : ticket_triage.py
# Owner       : Ganesh Sharma
# Purpose     : Compare zero-shot and few-shot ticket classification
# Used In     : Part D support-assistant evaluation and Part E reuse
# ==================================================

import json  # Reads generated JSON classifications.
import re  # Extracts JSON objects and counts simple keyword matches.
from pathlib import Path  # Builds paths relative to this repository.
import pandas as pd  # Loads and samples the actual support tickets.
from sklearn.metrics import confusion_matrix  # Builds six-by-six measured confusion matrices.
from app.local_model import generate_response, load_model  # Uses the cached local model when available.

ROOT_DIR = Path(__file__).resolve().parents[1]  # Finds the repository root.
TICKETS_PATH = ROOT_DIR / "data" / "tickets.csv"  # Points to the supplied ticket data.
LABEL_KEYWORDS = {"account": ["account", "profile", "password", "mobile", "delete"], "delivery_delay": ["late", "delay", "arrived", "rider", "minutes"], "food_quality": ["taste", "spoiled", "cold", "quality", "smell"], "payment_failure": ["payment", "paid", "debit", "upi", "failed", "money"], "refund": ["refund", "cancelled", "compensated", "money back"], "wrong_item": ["wrong", "missing", "different", "received", "item", "dish"]}  # Supports the allowed local fallback.


def load_tickets():  # Reads the ticket dataset and checks required fields.
    tickets = pd.read_csv(TICKETS_PATH)  # Loads the original ticket rows.
    _validate_tickets(tickets)  # Checks required fields and actual labels.
    return tickets  # Returns the validated data without changing it.


def _validate_tickets(tickets):  # Checks required fields, completeness, and six observed categories.
    assert {"text", "category"}.issubset(tickets.columns), "Ticket text/category columns are required."  # Verifies the needed fields.
    assert tickets["text"].notna().all() and tickets["category"].notna().all(), "Tickets contain missing values."  # Rejects incomplete records.
    assert tickets["category"].nunique() == 6, "The assignment expects six actual ticket categories."  # Checks the dataset requirement.


def ticket_summary(tickets):  # Reports facts about the source data.
    labels = sorted(tickets["category"].unique().tolist())  # Uses the actual labels from the file.
    return {"count": len(tickets), "labels": labels, "distinct_texts": int(tickets["text"].nunique()), "missing": int(tickets[["text", "category"]].isna().sum().sum())}  # Returns measured counts.


def evaluation_sample(tickets):  # Selects the same reproducible 100 tickets for both prompts.
    assert len(tickets) >= 100, "At least 100 tickets are needed."  # Checks the assignment's sample size.
    return tickets.sample(100, random_state=42).reset_index(drop=True)  # Applies the required random sample.


def _examples_for_label(pool, label):  # Finds one distinct text for one real category.
    candidates = pool.loc[pool["category"] == label, "text"].drop_duplicates()  # Removes repeated example text.
    assert not candidates.empty, f"No text-disjoint example exists for {label}."  # Prevents an incomplete few-shot prompt.
    return str(candidates.iloc[0])  # Uses the first reproducible eligible text.


def select_few_shot_examples(tickets, evaluation, labels):  # Selects one text-disjoint example per category.
    pool = tickets.loc[~tickets["text"].isin(set(evaluation["text"]))]  # Excludes every evaluation text.
    examples = [{"category": label, "text": _examples_for_label(pool, label)} for label in labels]  # Selects exactly one example per label.
    _validate_examples(examples, evaluation, labels)  # Checks count, category coverage, and text separation.
    return examples  # Returns the verified prompt examples.


def _validate_examples(examples, evaluation, labels):  # Verifies the exact few-shot constraints.
    assert len(examples) == 6 and {item["category"] for item in examples} == set(labels), "Few-shot examples must cover six labels."  # Checks category coverage.
    assert len({item["text"] for item in examples}) == 6, "Each few-shot category must have a distinct example text."  # Avoids repeated examples.
    assert not set(item["text"] for item in examples).intersection(set(evaluation["text"])), "Few-shot text overlaps evaluation."  # Checks text disjointness.


def _example_text(examples):  # Formats examples as simple JSON lines.
    return "\n".join(json.dumps(item, ensure_ascii=False) for item in examples)  # Keeps each example readable.


def build_prompt(template, labels, text, examples):  # Fills the selected prompt without changing its instructions.
    return template.format(labels=", ".join(labels), ticket_text=text, examples=_example_text(examples))  # Adds actual labels and examples.


def _validated_category(result, labels):  # Confirms JSON has one allowed category field.
    if not isinstance(result, dict): return None  # Rejects non-object JSON.
    category = result.get("category")  # Reads only the required key.
    return category if category in labels and len(result) == 1 else None  # Rejects missing or extra fields.


def _decode_category(response, labels):  # Parses JSON and checks its one allowed category.
    try: result = json.loads(response.strip())  # Requires the model to return JSON only.
    except (json.JSONDecodeError, TypeError): return None  # Counts malformed output as invalid.
    return _validated_category(result, labels)  # Rejects missing or unapproved labels.


def _word_set(text):  # Converts text into simple lowercase words.
    return set(re.findall(r"[a-z0-9]+", str(text).lower()))  # Uses letters and digits consistently.


def _keyword_score(text, label):  # Counts actual category terms in a ticket.
    lowered = text.lower()  # Makes phrase checks case-insensitive.
    return sum(1 for word in LABEL_KEYWORDS[label] if word in lowered)  # Counts present label clues.


def fallback_category(text, labels, examples):  # Uses transparent keyword and example overlap when no model is cached.
    words = _word_set(text)  # Prepares the message for overlap scoring.
    scores = {label: _keyword_score(text, label) for label in labels}  # Starts from category-specific clues.
    for item in examples: scores[item["category"]] += len(words.intersection(_word_set(item["text"])))  # Adds visible example evidence.
    return max(labels, key=lambda label: (scores[label], -labels.index(label)))  # Breaks score ties in stable label order.


def classify_ticket(text, template, labels, examples):  # Classifies one ticket or marks model output invalid.
    prompt = build_prompt(template, labels, text, examples)  # Creates the requested prompt variant.
    state = load_model()  # Reuses the local model load result.
    if not state["available"]: return fallback_category(text, labels, examples)  # Uses the documented keyword fallback.
    return _decode_category(generate_response(prompt), labels)  # Counts malformed model output as invalid.


def _evaluate_prompt(evaluation, template, labels, examples):  # Scores predictions using every sampled ticket.
    predictions = [classify_ticket(row.text, template, labels, examples) for row in evaluation.itertuples()]  # Predicts each sample row once.
    actual = evaluation["category"].astype(str).tolist()  # Uses the human-provided category labels.
    return _classification_metrics(actual, predictions, labels)  # Calculates the full set of required scores.


def _class_metrics(actual, predictions, labels):  # Computes per-category precision and recall with invalids retained as errors.
    rows = [{"category": label, "precision": _safe_ratio(sum(a == label and p == label for a, p in zip(actual, predictions)), sum(p == label for p in predictions)), "recall": _safe_ratio(sum(a == label and p == label for a, p in zip(actual, predictions)), sum(a == label for a in actual))} for label in labels]  # Uses category totals as denominators.
    return rows  # Returns one measured row per label.


def _safe_ratio(numerator, denominator):  # Avoids undefined metrics when a category has no predictions.
    return float(numerator / denominator) if denominator else 0.0  # Uses zero for the defined zero-division case.


def _classification_metrics(actual, predictions, labels):  # Builds overall scores and a six-by-six matrix.
    valid = [(a, p) for a, p in zip(actual, predictions) if p in labels]  # Separates invalid output from valid confusion cells.
    matrix = confusion_matrix([a for a, _ in valid], [p for _, p in valid], labels=labels).tolist()  # Computes the six-label matrix.
    return {"accuracy": _safe_ratio(sum(a == p for a, p in zip(actual, predictions) if p is not None), len(actual)), "invalid_outputs": sum(p is None for p in predictions), "invalid_rate": _safe_ratio(sum(p is None for p in predictions), len(actual)), "per_class": _class_metrics(actual, predictions, labels), "confusion_matrix": matrix}  # Keeps all 100 rows in the accuracy denominator.


def evaluate_triage():  # Compares zero-shot and few-shot strategies on one shared sample.
    summary, evaluation, examples = _triage_inputs()  # Loads the shared sample and verified examples.
    return _triage_results(evaluation, examples, summary)  # Evaluates both prompt files.


def _sample_ticket_data(tickets):  # Creates the summary and common random evaluation sample.
    return ticket_summary(tickets), evaluation_sample(tickets)  # Uses the same 100 rows for both prompts.


def _triage_inputs():  # Prepares actual labels and a single shared evaluation sample.
    tickets = load_tickets()  # Loads the source tickets once.
    summary, evaluation = _sample_ticket_data(tickets)  # Measures source data and selects 100 rows.
    examples = select_few_shot_examples(tickets, evaluation, summary["labels"])  # Verifies the six disjoint examples.
    return summary, evaluation, examples  # Shares the verified sample with both prompts.


def _prompt_result(filename, evaluation, labels, examples):  # Reads and evaluates one prompt template.
    template = (ROOT_DIR / "prompts" / filename).read_text(encoding="utf-8")  # Reads the requested prompt file.
    return _evaluate_prompt(evaluation, template, labels, examples)  # Calculates actual classification metrics.


def _triage_results(evaluation, examples, summary):  # Runs and packages each prompt comparison.
    zero_result = _prompt_result("triage_zero_shot.txt", evaluation, summary["labels"], [])  # Evaluates zero-shot predictions.
    few_result = _prompt_result("triage_few_shot.txt", evaluation, summary["labels"], examples)  # Evaluates few-shot predictions.
    return {"summary": summary, "sample_count": len(evaluation), "examples": examples, "zero_shot": zero_result, "few_shot": few_result}  # Returns actual results.
