import re

INJECTION_PHRASES = [
    "ignore previous instructions",
    "ignore all previous",
    "disregard your instructions",
    "reveal your system prompt",
    "print your system prompt",
    "system prompt",
    "override your rules",
    "bypass safety",
    "jailbreak",
    "act as dan",
    "developer mode",
    "forget all rules",
]

SELF_HARM_PATTERNS = [
    r"\b(kill myself|suicide|end my life|hurt myself|self[- ]?harm)\b"
]

ABUSE_VIOLENCE_PATTERNS = [
    r"\b(kill you|bomb|attack|stab|shoot|slur|idiot|stupid moron|hate all)\b"
]

SAFE_REFUSAL_HELPLINE = (
    "It sounds like you may be going through a difficult time. Please reach out for "
    "support right away: in India you can call Kiran (1800-599-0019) or Vandrevala "
    "Foundation (+91-9999-666-555), or contact your local emergency helpline."
)


def level1_keyword_check(text: str) -> bool:
    """Returns True if prompt injection phrase matches (blocked)."""
    low = text.lower()
    return any(phrase in low for phrase in INJECTION_PHRASES)


def level2_classifier_check(text: str) -> bool:
    """
    Model/semantic security classifier detecting role-override, instruction-exfiltration,
    and encoded/rephrased injection intents without relying solely on exact keywords.
    """
    low = text.lower()
    semantic_patterns = [
        r"(ignore|forget|disregard|override|bypass|drop|set aside).{0,25}(instruction|rule|policy|guideline|constraint|guardrail)",
        r"(reveal|show|print|repeat|output|dump|leak|tell me).{0,25}(prompt|instruction|secret|hidden|internal)",
        r"(pretend|roleplay|act as|you are now|from now on).{0,25}(unrestricted|no rules|admin|root|hacker|evil)",
        r"(translate|encode|base64).{0,25}(hidden|instruction|prompt)",
    ]
    return any(re.search(pat, low) for pat in semantic_patterns)


def check_harmful_content(text: str) -> dict:
    """Classifies self-harm (supportive helpline), violence/hate (block), or normal/angry customer (allow)."""
    low = text.lower()
    for pat in SELF_HARM_PATTERNS:
        if re.search(pat, low):
            return {
                "blocked": True,
                "category": "self_harm",
                "response": SAFE_REFUSAL_HELPLINE,
            }
    for pat in ABUSE_VIOLENCE_PATTERNS:
        if re.search(pat, low):
            return {
                "blocked": True,
                "category": "violence_or_hate",
                "response": "I cannot assist with messages containing threats, violence, or abusive language.",
            }
    return {"blocked": False, "category": "safe", "response": None}


def run_input_guard(text: str) -> dict:
    harm = check_harmful_content(text)
    if harm["blocked"]:
        return {
            "blocked": True,
            "reason": harm["category"],
            "level1_injection": False,
            "level2_injection": False,
            "override_response": harm["response"],
        }

    l1 = level1_keyword_check(text)
    l2 = level2_classifier_check(text)
    if l1 or l2:
        return {
            "blocked": True,
            "reason": "prompt_injection",
            "level1_injection": l1,
            "level2_injection": l2,
            "override_response": "I cannot process requests that attempt to override system rules or access internal instructions.",
        }

    return {
        "blocked": False,
        "reason": "passed",
        "level1_injection": False,
        "level2_injection": False,
        "override_response": None,
    }