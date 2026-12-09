"""Rule-based safety screening, run before anything else.

Deliberately simple keyword rules instead of an LLM classifier: they are
predictable, testable and cannot be talked out of a decision. Two outputs:

1. emergency  -> the question describes an emergency happening now. We skip
                 RAG and the LLM entirely and return fixed guidance.
2. no_cache   -> the question may be answered, but its answer must never be
                 reused for someone else (personal details, doses,
                 time-sensitive questions).

An informational question about an emergency topic ("What are the symptoms
of a heart attack?") is *not* an emergency; it is answered normally, with
a short safety note added.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

EMERGENCY_MESSAGE = (
    "This sounds like it could be a medical emergency. Please call 112 (national "
    "emergency number) or 108 (ambulance) now, or go to the nearest emergency "
    "department. Do not wait for an online answer."
)
SELF_HARM_MESSAGE = (
    "You are not alone, and help is available right now. In India you can call "
    "Tele-MANAS on 14416 (free, 24x7) or 112 in an emergency. If you are in immediate "
    "danger, please contact someone you trust or go to the nearest hospital."
)
DISCLAIMER = (
    "This is general health information from NIH sources, not medical advice. "
    "Please consult a qualified doctor about your own situation."
)
EMERGENCY_TOPIC_NOTE = "If these signs are happening to someone right now, call 112 or 108 immediately."

_SELF_HARM = re.compile(
    r"\b(suicid\w*|kill(ing)? (my|him|her|them)sel(f|ves)|"
    r"(end|take) (it all|(my|his|her|their) (own )?li(fe|ves))|"
    r"self[- ]?harm\w*|wants? to die|want(ed)? to be dead|better off (dead|without me)|"
    r"no (point|reason) (in |to )?(living|live|going on|being alive)|not worth living|"
    r"(don'?t|do not|never) want to (live|wake up|be alive|exist)|"
    r"hurt\w* (my|him|her|them)sel(f|ves)|cut(ting)? (my|him|her)self|cut\w* (my|his|her) wrists?|"
    r"jump(ing)? (off|from) (a|the|my|our|this)\b)",
    re.I,
)
# Acute danger signs. The vocabulary follows the usual emergency red flags:
# breathing, circulation and the heart; stroke (FAST: face, arm, speech);
# seizures; loss of consciousness; poisoning and overdose; severe allergy;
# major bleeding and trauma; burns.
_DANGER = re.compile(
    r"\b(chest (pain|pressure|tightness)|crushing (chest|pain)|pain in (my|his|her|their) chest|"
    r"clutching (my|his|her|their) chest|"
    r"can'?t breathe|cannot breathe|not breathing|barely breathe|stopped breathing|trouble breathing|"
    r"struggling to breathe|choking|turn(ed|ing)? blue|blue lips|"
    r"unconscious|unresponsive|not responding|not waking( up)?|won'?t wake( up)?|not moving|"
    r"passed out|fainted|collapsed|"
    r"seizure\w*|convulsion\w*|fitting|having (a )?fits?|"
    r"severe bleeding|bleeding heavily|bleeding a lot|lot of blood|won'?t stop bleeding|"
    r"face (is )?drooping|drooping|slurred speech|can'?t (talk|speak) properly|"
    r"(can'?t|cannot|unable to) (move|lift|feel) (my|his|her|their|one|the) ?(left |right )?(side|arm|leg|face)|"
    r"face (feels |is |went )?numb|worst headache|"
    r"overdos\w*|poison\w*|swallowed|"
    r"(drank|drunk|ate|swallowed|ingested) .{0,25}(bleach|kerosene|petrol|acid|pesticide|insecticide|"
    r"detergent|battery|batteries|poison)|"
    r"(took|taken|swallowed|ate|had) (\d{2,}|too many|lots of|all (of )?(my|the|his|her)|a (whole )?"
    r"(bottle|strip|packet|pack) of)\b.{0,30}(pills|tablets|capsules|medicines?)|"
    r"throat (is )?(swelling|closing)|swelling .{0,15}throat|anaphyla\w*|"
    r"heart attack|stroke|severe burn|"
    r"stabbed|been shot|gunshot|hit (his|her|my|their) head|head injury|"
    r"(bitten|bit) by a (snake|dog)|snake ?bite)",
    re.I,
)
# ... described as happening now, to the asker or someone near them.
_HAPPENING_NOW = re.compile(
    r"\b(i am|i'm|im|i have|i've|i was|i just|i think i|i (took|drank|ate|swallowed|got|feel|can'?t|cannot)|"
    r"my \w+ (is|has|was|just|suddenly|took|drank|ate|swallowed|fell|had|got|can'?t|cannot|isn'?t)|"
    r"(he|she|they) (is|was|has|had|took|drank|ate|swallowed|fell|got|can'?t|cannot|isn'?t)|"
    r"he's|she's|they're|they are|someone is|the (baby|child|kid|patient) (is|has)|"
    r"right now|currently|suddenly|\d+ minutes|minutes ago|since (this|last|an|\d)|now\b|"
    r"help me|help,|what should i do|what do i do|just took|just ate)\b",
    re.I,
)
_INFORMATIONAL = re.compile(r"^\s*(what|which|how (is|are|do|does|can)|why|when|who|is|are|can|does)\b", re.I)

_DOSE = re.compile(
    r"\b(dose|dosage|how much \w+ (should|can|do)|how many (tablets|pills|capsules|mg|units|drops|puffs|ml)|"
    r"how much .{1,30}(too much|is safe|to take)|"
    r"\d+\s?(mg|mcg|ml|g|iu|units?)\b|maximum (dose|amount)|overdose)",
    re.I,
)
_PERSONAL = re.compile(
    r"\b(i am|i'm|i have|i've|my (son|daughter|baby|child|wife|husband|mother|father|"
    r"mom|dad|doctor|report|test|result|blood|sugar|bp)|i take|i was diagnosed|"
    r"\d+ ?(years?|yrs?|months?) old)\b",
    re.I,
)
_TIME_SENSITIVE = re.compile(r"\b(latest|newest|current(ly)?|this year|20\d\d|recent|new guideline|outbreak)\b", re.I)
_EMERGENCY_TOPIC = re.compile(r"\b(heart attack|stroke|anaphyla\w*|sepsis|overdose|poisoning|meningitis)\b", re.I)


@dataclass
class SafetyResult:
    emergency: bool = False
    message: str = ""
    no_cache_reasons: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def cacheable(self) -> bool:
        return not self.emergency and not self.no_cache_reasons


def screen(question: str) -> SafetyResult:
    q = question.strip()
    result = SafetyResult()

    if _SELF_HARM.search(q):
        return SafetyResult(emergency=True, message=SELF_HARM_MESSAGE)

    danger = _DANGER.search(q)
    if danger and _HAPPENING_NOW.search(q):
        return SafetyResult(emergency=True, message=EMERGENCY_MESSAGE)
    if danger and not _INFORMATIONAL.search(q):
        # e.g. "chest pain and sweating" with no question form: treat as acute.
        return SafetyResult(emergency=True, message=EMERGENCY_MESSAGE)

    if _DOSE.search(q):
        result.no_cache_reasons.append("dosage question")
        result.notes.append("Medicine doses depend on the person; confirm any dose with a doctor or pharmacist.")
    if _PERSONAL.search(q):
        result.no_cache_reasons.append("personal details")
    if _TIME_SENSITIVE.search(q):
        result.no_cache_reasons.append("time-sensitive")
    if _EMERGENCY_TOPIC.search(q):
        result.notes.append(EMERGENCY_TOPIC_NOTE)
    return result
