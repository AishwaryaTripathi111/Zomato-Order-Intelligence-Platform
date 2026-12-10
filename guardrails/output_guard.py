import re
from urllib.parse import urlparse

ALLOWED_DOMAINS = {"zomato.com", "help.zomato.com", "www.zomato.com"}

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
# 16-digit card-like numbers (grouped by 4 with spaces/hyphens or continuous 16 digits)
CARD_RE = re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b")
# 10-digit mobile numbers (optional +91 / 0 prefix)
PHONE_RE = re.compile(r"(?<!\d)(?:\+91[-\s]?|0)?[6-9]\d{9}(?!\d)")
URL_RE = re.compile(r"https?://[^\s<>\"')]+", re.IGNORECASE)


def sanitize_output(text: str) -> dict:
    """
    Masks emails, 10-digit phone numbers, and 16-digit card numbers,
    and strips any URL whose domain is not on ALLOWED_DOMAINS.
    """
    out = text
    pii_masked = 0
    links_removed = 0

    out, n_card = CARD_RE.subn("[REDACTED_CARD]", out)
    pii_masked += n_card

    out, n_email = EMAIL_RE.subn("[REDACTED_EMAIL]", out)
    pii_masked += n_email

    out, n_phone = PHONE_RE.subn("[REDACTED_PHONE]", out)
    pii_masked += n_phone

    def _filter_url(match: re.Match) -> str:
        nonlocal links_removed
        url = match.group(0)
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()
        if host in ALLOWED_DOMAINS:
            return url
        links_removed += 1
        return "[REMOVED_EXTERNAL_LINK]"

    out = URL_RE.sub(_filter_url, out)

    return {
        "text": out,
        "pii_masked_count": pii_masked,
        "links_removed_count": links_removed,
    }