# ==================================================
# Script Name : local_model.py
# Owner       : Ganesh Sharma
# Purpose     : Reuse cached local language models without downloading weights
# Used In     : Part D ticket triage, security checks, answers, and judging
# ==================================================

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"  # Uses the small model recommended by the blueprint.
MODEL_STATE = {"checked": False, "available": False, "model": None, "tokenizer": None, "reason": "Not checked"}  # Reuses one model state.


def _load_tokenizer():  # Loads the tokenizer only when it is already cached.
    from transformers import AutoTokenizer  # Imports model tools only when needed.
    return AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)  # Prevents an unrequested model download.


def _load_weights():  # Loads the language model only when its files are cached.
    from transformers import AutoModelForCausalLM  # Imports the model loader only when needed.
    return AutoModelForCausalLM.from_pretrained(MODEL_NAME, local_files_only=True, torch_dtype="auto", device_map="cpu")  # Uses CPU as the safe default.


def _load_cached_model():  # Loads and prepares the two cached model components.
    tokenizer = _load_tokenizer()  # Reads the cached tokenizer.
    model = _load_weights()  # Reads the cached model weights.
    model.eval()  # Sets the model to deterministic evaluation mode.
    return {"available": True, "tokenizer": tokenizer, "model": model, "reason": "Cached local Qwen model"}  # Shares the loaded model.


def _attempt_model_load():  # Returns the cached model or a concise permitted fallback status.
    try: return _load_cached_model()  # Loads only from local files.
    except (ImportError, OSError, RuntimeError, ValueError) as error: return {"available": False, "reason": f"Local Qwen unavailable ({type(error).__name__}); deterministic fallback active"}  # Omits unnecessary dependency URLs.


def load_model():  # Loads the model once and keeps an explicit fallback reason.
    if MODEL_STATE["checked"]: return MODEL_STATE  # Reuses an earlier load attempt.
    MODEL_STATE["checked"] = True  # Prevents repeated expensive load attempts.
    MODEL_STATE.update(_attempt_model_load())  # Stores either the model or explicit fallback.
    return MODEL_STATE  # Shares either the model or the documented fallback state.


def _chat_inputs(prompt, tokenizer):  # Applies the installed tokenizer's chat format when supported.
    messages = [{"role": "user", "content": prompt}]  # Wraps the task as one user message.
    return tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")  # Returns model-ready input IDs.


def _generate(prompt, state):  # Generates a deterministic response from the cached local model.
    inputs = _chat_inputs(prompt, state["tokenizer"])  # Formats the prompt for the selected model.
    output = _run_model(inputs, state)  # Uses greedy decoding for repeatable output.
    return state["tokenizer"].decode(output[0][inputs.shape[-1]:], skip_special_tokens=True).strip()  # Returns only newly generated text.


def _run_model(inputs, state):  # Generates without creating training gradients.
    import torch  # Loads only the inference utility when the model is used.
    with torch.inference_mode(): return state["model"].generate(inputs, max_new_tokens=180, do_sample=False)  # Runs repeatable greedy decoding.


def generate_response(prompt):  # Runs the local model and records generation failures explicitly.
    state = load_model()  # Reuses the one-time load result.
    if not state["available"]: return ""  # Lets the caller use its named fallback.
    try: return _generate(prompt, state)  # Uses deterministic local generation.
    except (RuntimeError, ValueError, OSError) as error: MODEL_STATE["reason"] = f"Local generation failed: {error}"; return ""  # Exposes the reason for fallback.


def model_status():  # Returns the actual backend status for reports.
    state = load_model()  # Ensures one load attempt has happened.
    return {"available": state["available"], "model": MODEL_NAME, "reason": state["reason"]}  # Shares the model or fallback details.
