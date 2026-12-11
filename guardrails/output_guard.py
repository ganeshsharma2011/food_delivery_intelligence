# ==================================================
# Script Name : output_guard.py
# Owner       : Ganesh Sharma
# Purpose     : Mask personal data and remove unapproved links
# Used In     : Responses from the Part D support assistant
# ==================================================

import re  # Finds personal data and links in generated responses.
from urllib.parse import urlsplit  # Parses URLs so domain checks cannot be fooled by substrings.

ALLOWED_LINK_DOMAINS = {"support.example.com"}  # Uses one explicitly documented demonstration domain.
URL_PATTERN = re.compile(r"https?://[^\s<>()]+", flags=re.IGNORECASE)  # Finds complete web links in response text.


def mask_personal_values(text):  # Replaces email, phone, and card-like values with safe labels.
    text = re.sub(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", "[EMAIL_MASKED]", text, flags=re.IGNORECASE)  # Masks email addresses.
    text = re.sub(r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)", "[CARD_MASKED]", text)  # Masks sixteen-digit card-like numbers.
    return re.sub(r"(?<!\d)(?:\+?91[ -]?)?[6-9]\d{9}(?!\d)", "[PHONE_MASKED]", text)  # Masks ten-digit Indian mobile numbers.


def approved_link(url):  # Checks a parsed hostname against the exact allow-list boundary.
    host = (urlsplit(url).hostname or "").lower().rstrip(".")  # Reads the actual URL host.
    return any(host == domain or host.endswith("." + domain) for domain in ALLOWED_LINK_DOMAINS)  # Allows only the listed domain or its subdomains.


def replace_link(match):  # Keeps approved URLs and marks every other URL for removal.
    url = match.group(0).rstrip(".,!?;:")  # Separates common sentence punctuation from a link.
    suffix = match.group(0)[len(url):]  # Preserves punctuation after the URL.
    return (url if approved_link(url) else "[LINK_REMOVED]") + suffix  # Replaces unapproved destinations safely.


def filter_links(text):  # Applies URL parsing to every detected link.
    return URL_PATTERN.sub(replace_link, text)  # Removes links that do not pass the allow-list.


def filter_response(text):  # Applies privacy and link checks in a stable order.
    masked = mask_personal_values(text)  # Removes sensitive personal values first.
    filtered = filter_links(masked)  # Removes unapproved web destinations.
    return {"text": filtered, "changed": filtered != text}  # Reports the filtered response and whether it changed.
