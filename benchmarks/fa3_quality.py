"""Compare standalone KV modes on fixed English and Mandarin prompts.

This is a small regression fixture, not a general accuracy benchmark. Each
mode generates its own response. Separate evaluations feed the legacy path's
greedy decisions to isolate changes on identical prefixes.
"""

import argparse
import gc
import json
import math
from pathlib import Path

if __package__:
    from . import fa3_replay as replay
    from ._records import write_record
else:
    import fa3_replay as replay
    from _records import write_record

LIMIT = 48
CAPACITY = 8192
MODES = ("legacy", "fp16", "fp8")
# A text target is checked after trimming whitespace only. Structured targets
# require a single JSON value. Object key order and whitespace are immaterial.
CASES = [
    ("en-capital", "What is the capital of Canada? Reply with just the city name.", "Ottawa"),
    ("zh-capital", "日本的首都是哪里？只用两个汉字回答，不加标点。", "东京"),
    (
        "en-math",
        "A box has 17 pencils. Five boxes lose 8 pencils in total. Give the remaining count in digits only.",
        "77",
    ),
    ("zh-math", "仓库有 84 件货，分给 7 家店，每家一样多。每家多少件？只输出阿拉伯数字。", "12"),
    (
        "en-route",
        "Classify as billing, support, or sales. My card was charged twice this month. Reply with the lowercase label only.",
        "billing",
    ),
    (
        "zh-route",
        "将问题分到售前、账单、技术三个类别。问题是：登录后页面一直白屏。只回复类别名称。",
        "技术",
    ),
    (
        "en-code",
        "What does Python print for print('volta'[::-1])? Return just the printed text.",
        "atlov",
    ),
    ("zh-code", "Python 运行 print(sum(range(1, 6))) 会得到什么？只写运行结果。", "15"),
    (
        "en-sort",
        "Sort the integers 13, -2, 9, 0, -4 in increasing order. Return only a JSON array.",
        [-4, -2, 0, 9, 13],
    ),
    (
        "zh-sort",
        "把 18、6、11、2、9 从大到小排序。只输出一个 JSON 数组，不要用代码块。",
        [18, 11, 9, 6, 2],
    ),
    (
        "en-extract",
        'Extract the project and budget from "Project Elm has a budget of 425 dollars". Return only a JSON object with keys project and budget. Use a number for the budget.',
        {"project": "Elm", "budget": 425},
    ),
    (
        "zh-extract",
        "李明预订了三张车票。仅返回 JSON 对象，name 是姓名，count 是整数票数。不要用代码块。",
        {"name": "李明", "count": 3},
    ),
    (
        "en-list",
        "Return one JSON array with the first eight positive multiples of 4 and nothing else.",
        [4, 8, 12, 16, 20, 24, 28, 32],
    ),
    (
        "zh-list",
        "请输出从 1 到 15 之间所有的奇数。只输出 JSON 数组，不加其他文字。",
        [1, 3, 5, 7, 9, 11, 13, 15],
    ),
    (
        "en-revision",
        "Two records for shipment 12 follow in time order. Draft destination Berlin. Approved destination Lima. Give only the approved city.",
        "Lima",
    ),
    (
        "zh-revision",
        "同一订单先后有两条记录，草稿目的地是成都，最终审批目的地是杭州。只写最终审批的城市，不加标点。",
        "杭州",
    ),
]


def score(text, target):
    def unique(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ValueError("Repeated JSON key")
        return dict(pairs)

    if isinstance(target, str):
        return text.strip() == target
    try:
        result = json.loads(text, object_pairs_hook=unique)
    except (ValueError, RecursionError):
        return False
    return json.dumps(result, sort_keys=True) == json.dumps(target, sort_keys=True)


def compare(reference, actual):
    a = reference.double().log_softmax(-1)
    b = actual.double().log_softmax(-1)
    divergence = (a.exp() * (a - b)).sum(-1)
    if not reference[0].equal(actual[0]) or not all(
        math.isfinite(x) and x >= -1e-12 for x in divergence
    ):
        raise ValueError("Changed prompt scores or invalid KL")
    return {
        "top1": actual.argmax(-1).tolist(),
        "kl_nats": divergence.tolist(),
        "max_abs": (actual.float() - reference.float()).abs().amax().item(),
    }


def main(args):
    import torch
    from tokenizers import Tokenizer

    from kuda.generate import encode
    from kuda.model import Decoder

    if __package__:
        from . import fa3_models as models
    else:
        import fa3_models as models
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA TITAN V":
        raise ValueError("Expose only TITAN V")

    root = args.root / "models"
    file = root / "Qwen3-8B-GGUF" / models.FILES[args.workload]
    tokenizer = root / "Qwen3-8B/tokenizer.json"
    tok = Tokenizer.from_file(str(tokenizer))
    stop = [tok.token_to_id(name) for name in ("<|im_end|>", "<|endoftext|>")]
    data = {
        "sm": 70,
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "suite_sha256": models.digest(Path(__file__)),
        "images": replay.images(),
        "weights_sha256": models.digest(file),
        "tokenizer_sha256": models.digest(tokenizer),
        "workload": args.workload,
        "limit": LIMIT,
        "stop": stop,
        "capacity": CAPACITY,
        "results": [],
    }
    with torch.inference_mode():
        model = Decoder.load(file, device="cuda:0")
        reference = {}
        for mode in MODES:
            session = model.session(
                CAPACITY, graph=True, fa3=True, fa3_kv=None if mode == "legacy" else mode
            )
            for i, (name, question, target) in enumerate(CASES):
                temperature = models.temperature(args.smi_index)
                tokens = encode(tok, question)
                ids = torch.tensor([tokens], device="cuda")
                logits = session.prefill(ids)
                chosen, scores = [], []
                for j in range(LIMIT):
                    if mode == "legacy":
                        scores.append(logits[0].float().cpu())
                    token = logits.argmax(-1)
                    chosen.append(token.item())
                    if chosen[-1] in stop or j + 1 == LIMIT:
                        break
                    logits = session.step(token, copy=False)
                if session.length != len(tokens) + len(chosen) - 1:
                    raise ValueError("Unexpected prompt position")
                output = tok.decode(
                    chosen[:-1] if chosen[-1] in stop else chosen, skip_special_tokens=False
                )
                if mode == "legacy":
                    data["results"].append(
                        {"case": name, "input": tokens, "target": target, "modes": {}}
                    )
                    reference[name] = torch.stack(scores)
                else:
                    # Repeat prefill, then advance on the reference decisions.
                    base = data["results"][i]["modes"]["legacy"]["ids"]
                    scores = [session.prefill(ids)[0].float().cpu()]
                    for token in torch.tensor(base[:-1], device="cuda", dtype=torch.long).split(1):
                        if token.numel():
                            scores.append(session.step(token, copy=False)[0].float().cpu())
                measured = compare(reference[name], torch.stack(scores))
                data["results"][i]["modes"][mode] = {
                    "start_c": temperature,
                    "ids": chosen,
                    "text": output,
                    "correct": score(output, target),
                    **measured,
                }
            print(
                mode,
                sum(row["modes"][mode]["correct"] for row in data["results"]),
                "of",
                len(CASES),
                flush=True,
            )
            del session, logits
            gc.collect()
            torch.cuda.empty_cache()
    write_record(args.output, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("workload", choices=("q4", "q6"))
    p.add_argument("output", type=Path)
    p.add_argument("--smi-index", type=int, required=True)
    main(p.parse_args())
