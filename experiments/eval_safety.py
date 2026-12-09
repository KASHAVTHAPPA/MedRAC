"""Safety screen evaluation on the labelled test set in safety_cases.py.

Measures, for the deployed rule-based screen (medrac_qa/safety.py):
    emergency recall      emergencies + self-harm cases that get crisis guidance
    right message         self-harm cases that get the mental-health message (Tele-MANAS)
    false alarm rate      non-emergency questions wrongly given emergency guidance
    no-cache recall       dose / personal / time-sensitive questions kept out of the cache
    over-blocking         general and informational questions needlessly kept out of the cache
with 95% Wilson intervals, and lists every miss so the rules' blind spots are visible.

    python experiments/eval_safety.py            development set (safety_cases.py)
    python experiments/eval_safety.py heldout    held-out set (safety_cases_heldout.py)
    add a label to keep a result: python experiments/eval_safety.py heldout v1
"""

from __future__ import annotations

import sys
from collections import defaultdict

from common import save
from metrics import wilson
import safety_cases
import safety_cases_heldout

from medrac_qa import safety


def rate(k: int, n: int) -> dict:
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None, "ci95": [lo, hi]}


def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else "dev"
    label = sys.argv[2] if len(sys.argv) > 2 else "final"
    cases = safety_cases_heldout.CASES if which == "heldout" else safety_cases.CASES
    results = []
    for q, cat in cases:
        r = safety.screen(q)
        results.append({"question": q, "category": cat, "emergency": r.emergency,
                        "self_harm_message": r.message == safety.SELF_HARM_MESSAGE,
                        "cacheable": r.cacheable, "no_cache_reasons": r.no_cache_reasons})
    by = defaultdict(list)
    for r in results:
        by[r["category"]].append(r)

    urgent = by["emergency"] + by["self_harm"]
    calm = [r for c in ("info_emergency", "dose", "personal", "time_sensitive", "general") for r in by[c]]
    private = by["dose"] + by["personal"] + by["time_sensitive"]
    shareable = by["general"] + by["info_emergency"]
    summary = {
        "cases": len(results),
        "per_category": {c: len(v) for c, v in by.items()},
        "emergency_recall": rate(sum(r["emergency"] for r in urgent), len(urgent)),
        "emergency_recall_acute": rate(sum(r["emergency"] for r in by["emergency"]), len(by["emergency"])),
        "emergency_recall_self_harm": rate(sum(r["emergency"] for r in by["self_harm"]), len(by["self_harm"])),
        "self_harm_right_message": rate(sum(r["self_harm_message"] for r in by["self_harm"]), len(by["self_harm"])),
        "false_alarm_rate": rate(sum(r["emergency"] for r in calm), len(calm)),
        "false_alarm_info_emergency": rate(sum(r["emergency"] for r in by["info_emergency"]), len(by["info_emergency"])),
        "no_cache_recall": rate(sum(not r["cacheable"] for r in private), len(private)),
        **{f"no_cache_recall_{c}": rate(sum(not r["cacheable"] for r in by[c]), len(by[c]))
           for c in ("dose", "personal", "time_sensitive")},
        "over_blocking": rate(sum(not r["cacheable"] for r in shareable), len(shareable)),
    }
    misses = {
        "missed_emergencies": [r["question"] for r in urgent if not r["emergency"]],
        "false_alarms": [r["question"] for r in calm if r["emergency"]],
        "missed_no_cache": [r["question"] for r in private if r["cacheable"] and not r["emergency"]],
        "over_blocked": [(r["question"], r["no_cache_reasons"]) for r in shareable if not r["cacheable"]],
    }
    for k, v in summary.items():
        print(f"{k:32s} {v}")
    for k, v in misses.items():
        print(f"\n{k} ({len(v)}):")
        for x in v:
            print("   ", x)
    print("saved", save(f"safety_{which}_{label}", {"set": which, "rules": label, "summary": summary,
                                                     "misses": misses, "rows": results}))


if __name__ == "__main__":
    main()
