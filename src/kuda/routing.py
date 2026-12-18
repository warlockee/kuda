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


def _instructions():
    text = "<|im_start|>system\n" + SYSTEM + "<|im_end|>\n"
    for example, answer in EXAMPLES:
        text += (
            f"<|im_start|>user\n{example}<|im_end|>\n<|im_start|>assistant\n{answer}<|im_end|>\n"
        )
    return text


def shared_prefix(tokenizer, *, tiled=False):
    # In the extended schedule both engines may reuse three more constant
    # tokens. Require an exact prefix match against each full tokenization.
    text = _instructions() + ("<|im_start|>user\n" if tiled else "")
    return tokenizer.encode(text, add_special_tokens=False).ids


def prompt_ids(tokenizer, request, *, semantic=False):
    if not semantic:
        return encode(tokenizer, PROMPT + request)
    text = _instructions() + f"<|im_start|>user\n{request}<|im_end|>\n<|im_start|>assistant\n"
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


class Qwen35Router:
    """Serial, three-way routing example with a cached system prompt and demonstrations.

    Scores are normalized over three single tokens only. They are not calibrated
    probabilities. Keep decisions subject to application-level validation.
    """

    @torch.inference_mode()
    def __init__(self, model, tokenizer, *, capacity=512, reuse=True, graph_tokens=0, tiled=False):
        if type(graph_tokens) is not int or not 0 <= graph_tokens <= 512:
            raise ValueError("Use zero or a suffix bucket of 1 to 512 tokens")
        if tiled and graph_tokens:
            raise ValueError("Tiled routing already selects three graph buckets")
        if (tiled or graph_tokens) and not reuse:
            raise ValueError("The captured suffix requires a reusable prefix")
        self.tokenizer = tokenizer
        self.device = model.device
        self.keys = choices(tokenizer, semantic=True)
        self.prefix = shared_prefix(tokenizer, tiled=tiled) if reuse else []
        self._captures = {}
        self._tiles = None
        if tiled:
            from ._routing_tiles import BUCKETS, RouteTiles

            self.buckets = BUCKETS
        else:
            self.buckets = (graph_tokens,) if graph_tokens else ()
        self.graph_tokens = max(self.buckets, default=0)
        if self.graph_tokens and (
            not self.prefix or self.graph_tokens + len(self.prefix) > capacity
        ):
            raise ValueError("Prefix and graph bucket must fit in the session")
        self._session = model.session(capacity=capacity, graph=False, adaptive=True)
        if self.prefix:
            ids = torch.tensor(self.prefix, device=self.device, dtype=torch.int32)
            self._session.prefill(ids)
            self._session.save_prefix()
            if tiled:
                self._tiles = RouteTiles(model.layers)
                if not self._tiles.gates:
                    raise ValueError("Tiled mode requires Q4_K gate/up projections")
            for size in self.buckets:
                self._captures[size] = self._capture(size)

    def _capture(self, size):
        from .quant import PackedWeight

        session = self._session
        start, states = session._prefix
        # Only the three candidates are required. Keep their original
        # packed codes and metadata, including per-row affine scales.
        weight = session.model.output
        rows = torch.tensor(self.keys, device=self.device)
        head = PackedWeight(
            weight.codes.index_select(0, rows),
            weight.scales.index_select(0, rows),
            weight.format,
            weight.k,
            weight.fp32_q4,
        )
        inputs = torch.zeros(size + 1, device=self.device, dtype=torch.int32)
        options = {"project": self._tiles} if self._tiles is not None else {}

        def run():
            session._restore(start, states)
            # Right padding cannot affect an earlier causal hidden state. It
            # *does* change the final recurrent state. Always restore before use.
            return session._run(
                inputs[:-1],
                session.position,
                start,
                select=inputs[-1:],
                output=head,
                **options,
            ).float()

        with torch.cuda.device(self.device):
            capture = torch.cuda.Stream()
            capture.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(capture):
                run()
                run()
            capture.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=capture):
                out = run()
        session.length = 0
        # Each graph holds raw device addresses. Keep its static buffers
        # alive even when a later capture replaces another bucket's output.
        return graph, inputs, out, head

    def encode(self, request):
        if not request.strip() or "<|" in request:
            raise ValueError("Provide a plain-text request without control tokens")
        ids = prompt_ids(self.tokenizer, request, semantic=True)
        if ids[: len(self.prefix)] != self.prefix or len(ids) > self._session.capacity:
            raise ValueError("Token prefix mismatch or request exceeds session capacity")
        return ids

    @torch.inference_mode()
    def scores(self, ids):
        if not self.prefix:
            values = self._session.prefill(torch.tensor(ids, device=self.device, dtype=torch.int32))
        else:
            if ids[: len(self.prefix)] != self.prefix:
                raise ValueError("Token prefix mismatch")
            tokens = ids[len(self.prefix) :]
            if 0 < len(tokens) <= self.graph_tokens:
                size = next(b for b in self.buckets if b >= len(tokens))
                graph, inputs, out, _ = self._captures[size]
                padded = tokens + [0] * (size - len(tokens)) + [len(tokens) - 1]
                inputs.copy_(torch.tensor(padded, dtype=torch.int32))
                graph.replay()
                self._session.length = 0
                return out.clone()
            tail = torch.tensor(tokens, device=self.device, dtype=torch.int32)
            values = self._session.from_prefix(tail)
        return values[self.keys].float()

    def __call__(self, request):
        scores = self.scores(self.encode(request))
        if not torch.isfinite(scores).all().item():
            raise ArithmeticError("Non-finite label score")
        return LABELS[scores.argmax().item()], scores.softmax(-1).tolist()
