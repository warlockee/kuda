"""A small constrained-choice prompt for Qwen chat models."""

import torch

from .generate import encode

LABELS = ("BILLING", "TECH", "SALES")
PROMPT = (
    "Route this customer request. A = payments and refunds. B = technical support. "
    "C = sales and quotes. Answer with A, B, or C only. Request: "
)


# A second, explicitly named prompt variant for models that struggle
# to learn an arbitrary A/B/C mapping from one instruction.
WORDS = ("billing", "technical", "sales")
EXAMPLES = (
    ("I need to change the credit card on file.", "billing"),
    ("My screen goes blank every few seconds.", "technical"),
    ("We would like to explore a business subscription.", "sales"),
)
SYSTEM = (
    "Classify the user's ticket. Reply with exactly one word from this list.\n"
    "billing = charges, invoices, payment and refund issues (账单、付款与退款)\n"
    "technical = errors, troubleshooting and account access (故障与技术支持)\n"
    "sales = pricing, purchase enquiries and product demos (售前咨询与采购)\n"
)


def choices(tokenizer, *, semantic=False):
    keys = [tokenizer.token_to_id(letter) for letter in (WORDS if semantic else "ABC")]
    if None in keys or len(set(keys)) != 3:
        raise ValueError("Expected three distinct one-token labels")
    return keys


def prompt_ids(tokenizer, request, *, semantic=False):
    if not semantic:
        return encode(tokenizer, PROMPT + request)
    text = "<|im_start|>system\n" + SYSTEM + "<|im_end|>\n"
    for example, answer in EXAMPLES:
        text += (
            f"<|im_start|>user\n{example}<|im_end|>\n<|im_start|>assistant\n{answer}<|im_end|>\n"
        )
    text += f"<|im_start|>user\n{request}<|im_end|>\n<|im_start|>assistant\n"
    if tokenizer.token_to_id("<think>") is not None:
        text += "<think>\n\n</think>\n\n"
    return tokenizer.encode(text, add_special_tokens=False).ids


@torch.inference_mode()
def route(session, tokenizer, request, *, semantic=False):
    """Return the selected label and a softmax restricted to the three candidates."""
    keys = choices(tokenizer, semantic=semantic)
    ids = prompt_ids(tokenizer, request, semantic=semantic)
    if session.batch != 1 or len(ids) > session.capacity:
        raise ValueError("Use an in-context request and a batch-one session")
    logits = session.prefill(torch.tensor([ids], device=session.device))
    scores = logits[0, keys].float().softmax(-1)
    return LABELS[scores.argmax().item()], scores.tolist()
