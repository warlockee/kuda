"""Read a small, local three-class routing evaluation without logging any message text."""

import json
from pathlib import Path

LABELS = ("BILLING", "TECH", "SALES")
EXAMPLES = {
    key: Path(__file__).resolve().parent / "fixtures" / f"route-{key}.jsonl"
    for key in ("mixed", "challenge")
}


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Repeated key")
    return result


def load(path):
    cases, seen = [], set()
    with path.open("rb") as stream:
        while line := stream.readline(32769):
            number = len(cases) + 1
            if number > 256 or len(line) > 32768:
                raise ValueError("Use at most 256 tickets and 32 KiB per line")
            try:
                obj = json.loads(line.decode("utf8"), object_pairs_hook=_unique)
                if type(obj) is not dict or set(obj) != {"label", "text"}:
                    raise ValueError
                text = obj["text"].strip()
                key = " ".join(text.casefold().split())
                if (
                    not text
                    or key in seen
                    or "<|" in text
                    or "\x00" in text
                    or "<think>" in key
                    or "</think>" in key
                ):
                    raise ValueError
                text.encode("utf8", errors="strict")
                label = LABELS.index(obj["label"])
            except (AttributeError, ValueError, RecursionError):
                raise ValueError(f"Invalid or duplicate ticket on line {number}") from None
            cases.append((label, text))
            seen.add(key)
    if {a for a, _ in cases} != {0, 1, 2}:
        raise ValueError("Include at least one example of each of BILLING, TECH and SALES")
    return cases
