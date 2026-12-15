# ==================================================
# Script Name : support_assistant.py
# Owner       : Ganesh Sharma
# Purpose     : Answer customer questions with retrieval and safety checks
# Used In     : Part D evaluation and Part E FastAPI integration
# ==================================================

import json  # Reads the selected retriever and refusal threshold.
from pathlib import Path  # Builds prompt and configuration paths.
from app.local_model import generate_response  # Reuses the local language model.
from app.retrieval import dense_search, hybrid_search, bm25_search, reranked_search  # Reuses initialized retrieval strategies.
from guardrails.input_guard import check_harmful_content, check_prompt_injection  # Checks unsafe content before answering.
from guardrails.output_guard import filter_response  # Masks private data in the final response.

ROOT_DIR = Path(__file__).resolve().parents[1]  # Finds the repository root.
CONFIG_PATH = ROOT_DIR / "app" / "support_config.json"  # Points to the measured reusable configuration.
REFUSAL_TEXT = "I don't have information about that. Please contact support."  # Uses the exact required threshold refusal.
RETRIEVERS = {"Dense": dense_search, "BM25": bm25_search, "Hybrid": hybrid_search, "Re-ranked": reranked_search}  # Maps config names to functions.


def load_support_config():  # Reads the selected settings saved by evaluation.
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))  # Loads the measured retriever and threshold.
    assert config["retriever"] in RETRIEVERS, "Configured retriever is not supported."  # Prevents an invalid selection.
    return config  # Shares the reusable assistant settings.


def _format_context(results):  # Formats at most three retrieved policies for answer generation.
    return "\n\n".join(row["text"] for row in results[:3])  # Keeps the indexed policy ID exactly once.


def _grounded_answer(question, results):  # Uses the local model or returns only the top policy.
    context = _format_context(results)  # Limits the answer context to the top three sources.
    template = (ROOT_DIR / "prompts" / "rag_answer.txt").read_text(encoding="utf-8")  # Reads the approved grounding prompt.
    generated = generate_response(template.format(context=context, question=question))  # Requests a context-only response.
    return (generated, [row["doc_id"] for row in results[:3]]) if generated else (results[0]["text"], [results[0]["doc_id"]])  # Uses one policy in the fallback.


def _blocked_result(text, decisions, sources=None):  # Returns a safe structured response without normal generation.
    return {"answer": text, "refused": True, "sources": sources or [], "guardrail_decisions": decisions}  # Keeps the required reusable fields.


def _dense_refusal(question, threshold, decisions):  # Applies the cosine threshold before answer generation.
    dense = dense_search(question, 1)  # Measures dense cosine similarity for every retriever configuration.
    score = dense[0]["similarity"] if dense else 0.0  # Uses zero when no dense policy is returned.
    decisions["dense_similarity"] = score  # Records the actual similarity decision.
    return _blocked_result(REFUSAL_TEXT, decisions) if score < threshold else None  # Refuses before invoking the answer model.


def _produce_answer(question, config, decisions):  # Retrieves selected sources and filters the grounded answer.
    results = RETRIEVERS[config["retriever"]](question, 10)  # Uses the selected production retriever.
    if not results: return _blocked_result(REFUSAL_TEXT, decisions)  # Refuses when the selected retriever has no result.
    answer_text, sources = _grounded_answer(question, results)  # Keeps the answer and its actual sources together.
    return _filter_answer(answer_text, sources, decisions)  # Applies output privacy and link checks.


def _answer_after_checks(question, config, decisions):  # Applies refusal first, then retrieves and generates.
    refusal = _dense_refusal(question, config["threshold"], decisions)  # Checks the highest dense cosine similarity.
    if refusal: return refusal  # Stops low-similarity questions before answer generation.
    return _produce_answer(question, config, decisions)  # Generates only after the dense check passes.


def _filter_answer(answer_text, sources, decisions):  # Filters generated text and records the output decision.
    filtered = filter_response(answer_text)  # Masks personal data and removes unsafe links.
    decisions["output_filtered"] = filtered["changed"]  # Reports whether the text was changed.
    return {"answer": filtered["text"], "refused": False, "sources": sources, "guardrail_decisions": decisions}  # Returns the required response fields.


def _harmful_result(question):  # Stops harmful content before prompt-injection or retrieval checks.
    harmful = check_harmful_content(question)  # Checks harmful content before any retrieval.
    return (_blocked_result(harmful["response"], {"harmful": harmful}), harmful) if harmful["action"] != "allow" else (None, harmful)  # Stops or allows with evidence.


def _injection_result(question, harmful):  # Stops prompt injection before policy search.
    injection = check_prompt_injection(question)  # Checks prompt injection before policy search.
    decisions = {"harmful": harmful, "injection": injection}  # Records both pre-answer guardrail decisions.
    result = _blocked_result("I can only help with food-delivery support questions.", decisions) if injection["blocked"] else None  # Stops injected requests.
    return result, decisions  # Continues only when neither level blocks the message.


def _first_guard(question):  # Runs content safety before prompt-injection checks.
    blocked, harmful = _harmful_result(question)  # Checks harmful content first.
    return (blocked, {"harmful": harmful}) if blocked else _injection_result(question, harmful)  # Runs injection checks only when allowed.


def answer(question, config=None, resources_ready=True):
    blocked, decisions = _first_guard(question)  # Checks harmful content and prompt injection first.
    if blocked: return blocked  # Prevents blocked requests from reaching retrieval or answer generation.
    if not resources_ready:
        return _blocked_result(REFUSAL_TEXT, decisions)
    return _answer_after_checks(question, config or load_support_config(), decisions)
