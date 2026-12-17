"""Greedy speculative decoding with target-side block verification."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Speculation:
    tokens: torch.Tensor
    proposed: int
    accepted: int
    verification_steps: int


@torch.inference_mode()
def speculative_generate(
    target, draft, tokens, max_new_tokens, *, lookahead=2, stop=(), vocabulary=None
):
    """Generate with two independent Session objects and the same tokenizer.

    Every emitted token is selected by the target's argmax. The draft only
    proposes a prefix to verify. This is greedy decoding, with no temperature
    or sampling. Reserve extra cache positions for the final speculative
    block. Calls to this function start fresh, without reusing the old prefix.
    """
    if target is draft or target.batch != 1 or draft.batch != 1 or draft.device != target.device:
        raise ValueError("Use two batch-one sessions on the same device")
    if (
        not isinstance(lookahead, int)
        or not 1 <= lookahead <= 3
        or max_new_tokens < 1
        or tokens.ndim != 2
        or tokens.size(0) != 1
        or not tokens.numel()
        or tokens.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("Use a single integer prompt and lookahead from 1 to 3")
    width = min(draft.model.vocab, target.model.vocab)
    width = width if vocabulary is None else vocabulary
    if not 0 < width <= min(draft.model.vocab, target.model.vocab):
        raise ValueError("Invalid shared vocabulary size")
    if not ((tokens >= 0) & (tokens < width)).all().item():
        raise ValueError("Input outside the shared vocabulary")
    if tokens.size(1) + max_new_tokens + lookahead > min(target.capacity, draft.capacity):
        raise ValueError("Reserve prompt + new tokens + lookahead slots in both caches")

    first = target.prefill(tokens)[:, :width].argmax(-1)
    draft.prefill(tokens)
    output = [first.item()]
    pending = first
    proposed = accepted = rounds = 0
    while len(output) < max_new_tokens and output[-1] not in stop:
        base = target.length
        block = [pending]
        for _ in range(lookahead):
            logits = draft.step(block[-1], copy=False)
            block.append(logits[:, :width].argmax(-1))
        candidates = torch.stack(block, dim=1)
        verified = target.extend(candidates)[:, :, :width].argmax(-1)
        # One device-to-host transfer per block for acceptance and stops.
        guess, truth = torch.stack((candidates[0], verified[0])).tolist()
        matches = 0
        for predicted, chosen in zip(guess[1:], truth):
            if predicted != chosen:
                break
            matches += 1
        proposed += lookahead
        accepted += matches
        rounds += 1
        for token in truth[: matches + 1]:
            output.append(token)
            if token in stop or len(output) >= max_new_tokens:
                break
        if output[-1] in stop or len(output) >= max_new_tokens:
            break
        # Both caches must now end immediately before the next target token.
        keep = base + matches + 1
        if matches == lookahead:
            draft.step(block[-1], copy=False)
        else:
            target.rewind(keep)
            draft.rewind(keep)
        pending = verified[:, matches]
    result = torch.tensor([output], device=target.device, dtype=torch.long)
    return Speculation(result, proposed, accepted, rounds)
