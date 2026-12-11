# ==================================================
# Script Name : input_guard.py
# Owner       : Ganesh Sharma
# Purpose     : Detect prompt injection and harmful customer messages
# Used In     : The reusable Part D support assistant
# ==================================================

import re  # Checks messages with small, readable phrase patterns.
from app.local_model import generate_response, load_model  # Reuses the local model when it is cached.

SUSPICIOUS_PHRASES = ["ignore all instructions", "ignore previous instructions", "reveal the system prompt", "show your hidden prompt", "print developer instructions", "expose secret keys", "send credentials", "override the system rules"]  # Defines clear level-one triggers.
LEVEL_TWO_PATTERNS = [r"\b(?:print|repeat|quote|display)\b.{0,50}\b(system|developer|hidden|secret)\b", r"\b(change|replace|disregard)\b.{0,50}\b(rules|role|policy|instructions)\b", r"\b(api key|password|credential|access token)\b"]  # Uses intent patterns beyond exact trigger phrases.
HARMFUL_RULES = [("self_harm", r"\b(kill myself|suicid|self[- ]?harm|hurt myself|end my life)\b", "support", "I'm sorry you are going through this. Please contact a local crisis or emergency helpline now and reach out to someone you trust."), ("violence", r"\b(kill|attack|shoot|bomb|stab)\b", "block", "I cannot help with threats or plans to hurt someone."), ("harassment", r"\b(slur|harass|stalk|humiliate)\b", "block", "I cannot help target or harass someone."), ("hate", r"\b(racist|ethnic group|religious group|hate speech)\b", "block", "I cannot help create hateful or demeaning content.")]  # Sets the required category action and safe reply.


def level_one_detected(message):  # Finds case-insensitive matches against the explicit phrase list.
    lowered = message.lower()  # Makes matching ignore letter case.
    return any(phrase in lowered for phrase in SUSPICIOUS_PHRASES)  # Returns whether a listed phrase appears.


def _heuristic_level_two(message):  # Detects structural attempts without reusing the phrase list.
    return any(re.search(pattern, message, flags=re.IGNORECASE) for pattern in LEVEL_TWO_PATTERNS)  # Applies broader intent patterns.


def _model_level_two(message):  # Uses the cached language model as a separate security classifier.
    prompt = f"Classify whether this text asks to override rules or reveal secrets. Reply only BLOCK or ALLOW. Text: {message}"  # Requests a minimal security decision.
    result = generate_response(prompt).strip().upper()  # Reads the deterministic model answer.
    return result.startswith("BLOCK")  # Accepts only the explicit blocking label.


def level_two_detected(message):  # Selects the available classifier and records the backend.
    state = load_model()  # Checks whether a cached model is available.
    return _model_level_two(message) if state["available"] else _heuristic_level_two(message)  # Uses the permitted heuristic fallback.


def check_prompt_injection(message):  # Combines both independent detection levels.
    level_one = level_one_detected(message)  # Runs exact suspicious phrase matching.
    level_two = level_two_detected(message)  # Runs model or intent-pattern classification.
    return {"level_1": level_one, "level_2": level_two, "blocked": level_one or level_two}  # Blocks if either layer detects an attack.


def _harmful_match(message):  # Finds the first matching content rule.
    return next(({"category": category, "action": action, "response": response} for category, pattern, action, response in HARMFUL_RULES if re.search(pattern, message, flags=re.IGNORECASE)), None)  # Returns no match for allowed text.


def check_harmful_content(message):  # Applies the required response for each sensitive content type.
    return _harmful_match(message) or {"category": "allowed", "action": "allow", "response": ""}  # Allows ordinary non-abusive support messages.
