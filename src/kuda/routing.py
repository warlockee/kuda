"""A small constrained-choice prompt for Qwen chat models."""

import torch

from .generate import encode

LABELS = ("BILLING", "TECH", "SALES")
PROMPT = (
    "Route this customer request. A = payments and refunds. B = technical support. "
    "C = sales and quotes. Answer with A, B, or C only. Request: "
)


def choices(tokenizer):
    keys = [tokenizer.token_to_id(letter) for letter in "ABC"]
    if None in keys or len(set(keys)) != 3:
        raise ValueError("Expected three distinct single-letter tokens")
    return keys


def prompt_ids(tokenizer, request):
    return encode(tokenizer, PROMPT + request)


@torch.inference_mode()
def route(session, tokenizer, request):
    """Return the selected label and a softmax restricted to the three candidates."""
    keys = choices(tokenizer)
    ids = prompt_ids(tokenizer, request)
    if session.batch != 1 or len(ids) > session.capacity:
        raise ValueError("Use an in-context request and a batch-one session")
    logits = session.prefill(torch.tensor([ids], device=session.device))
    scores = logits[0, keys].float().softmax(-1)
    return LABELS[scores.argmax().item()], scores.tolist()
