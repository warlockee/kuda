"""Bilingual constrained-choice routing on the same CPU token lists and candidate IDs."""

import argparse
import hashlib
import json
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from kuda.model import Decoder
from kuda.routing import LABELS, choices, prompt_ids

# Hand-authored examples, eight per label. Never use real customer data.
REQUESTS = [
    (0, "My plan renewed twice yesterday. Can I get one payment back?"),
    (1, "The desktop client freezes when I try to export a PDF."),
    (2, "Could I get your volume pricing for 42 team members?"),
    (2, "Can a nonprofit get a discount on an annual license?"),
    (0, "I already paid the invoice, but the balance still shows as overdue."),
    (1, "Where can I recover a lost two-factor authentication device?"),
    (1, "The sync spinner never stops even after restarting my laptop."),
    (2, "We are evaluating your enterprise plan. Can we arrange a demo?"),
    (0, "Please send a receipt for my most recent subscription payment."),
    (1, "All of our uploads are failing with error 503."),
    (0, "What happened to the refund for the order I cancelled?"),
    (2, "How much would it cost to buy five additional seats?"),
    (1, "我改完密码就一直进不去，重置链接也打不开。"),
    (0, "昨天续费时同一笔款扣了两次，能退回多扣的那笔吗？"),
    (2, "能发一份五十人团队的年度采购报价吗？"),
    (0, "上个月的发票抬头写错了，麻烦帮我重新开一下。"),
    (2, "学校批量购买账号有什么优惠？"),
    (1, "导出表格的时候程序闪退，怎么排查？"),
    (2, "想先约个产品演示，再决定买哪种套餐。"),
    (1, "电脑端看不到手机端刚刚保存的文件，怎么恢复同步？"),
    (0, "订阅订单取消一周了，退款什么时候能到账？"),
    (2, "准备给三个分公司采购，请安排销售人员联系。"),
    (0, "我收到一张并非本人消费的账单，想要核实一下。"),
    (1, "新版本安装后摄像头黑屏，之前一直可以用。"),
]


# Frozen before the semantic prompt's first run. Keep separate from the
# original development set. These are still synthetic task checks.
HELD_OUT = [
    (2, "Is there a free evaluation before our company buys a license?"),
    (0, "I cancelled before the trial ended but my card was billed."),
    (1, "A shared link opens a blank browser tab for every colleague."),
    (0, "My bank transferred the money yet your portal says unpaid."),
    (1, "I need help restoring files lost after the last update."),
    (2, "We are comparing vendors and would like a price list."),
    (1, "Our webhook stopped delivering events to the test environment."),
    (2, "Do you offer a monthly option for a new team of twelve?"),
    (0, "What is the unfamiliar debit on my statement from yesterday?"),
    (1, "I cannot pair the mobile device with the desktop client."),
    (0, "Can you split my paid invoice into two receipts?"),
    (2, "I'd like to speak with someone about purchasing an on-premise edition."),
    (2, "我们准备新开一个海外团队，能安排人介绍套餐吗？"),
    (1, "开启离线模式后文档里的图片都加载不出来。"),
    (0, "公司需要一份上季度的付款明细用于报销。"),
    (1, "邀请邮件里的激活按钮没有反应，链接也打不开。"),
    (2, "想给工作室添购二十个授权，有批量折扣吗？"),
    (0, "已经退订了，为什么今天信用卡还在扣费？"),
    (0, "银行卡已经扣款，但订单仍然显示待支付。"),
    (2, "采购之前能否试用专业版一周？"),
    (1, "导入客户名单时中文全变成了乱码。"),
    (2, "请问教育版每年每人多少钱？"),
    (0, "我的电子发票金额和实际支付的金额对不上。"),
    (1, "换手机之后收不到登录验证码了。"),
]


def summarize(rows, warmup, reps, questions):
    if len(rows) != (reps + warmup) * len(questions):
        raise ValueError("Incomplete trial")
    warm = [r for r in rows if r["iteration"] >= 0]
    by_query = [[] for _ in questions]
    for index, r in enumerate(rows):
        it, q = divmod(index, len(questions))
        if r["iteration"] != it - warmup or q != r["query"] or not 0 <= r["label"] < 3:
            raise ValueError("Unexpected query order or label")
        if it >= warmup:
            by_query[q].append(r["label"])
    pred = [p[0] for p in by_query]
    ms = [r["ms"] for r in warm]
    return {
        "stable": all(len(set(p)) == 1 for p in by_query),
        "correct": sum(a == b[0] for a, b in zip(pred, questions)),
        "correct_en": sum(a == b[0] for a, b in zip(pred[:12], questions[:12])),
        "correct_zh": sum(a == b[0] for a, b in zip(pred[12:], questions[12:])),
        "selected": pred,
        "median_ms": round(statistics.median(ms), 4),
        "p95_ms": round(statistics.quantiles(ms, n=20, method="inclusive")[-1], 4),
        "runs": rows,
    }


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("runner", type=Path)
    p.add_argument("--transformers", type=Path, help="Corresponding FP16 model, if it fits")
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument(
        "--semantic", action="store_true", help="Use named labels with three fixed examples"
    )
    p.add_argument(
        "--held-out", action="store_true", help="Use the second, disjoint set of requests"
    )
    args = p.parse_args()
    questions = HELD_OUT if args.held_out else REQUESTS
    if args.reps < 1 or args.warmup < 1:
        p.error("Use at least one complete warmup and one measured pass")
    tok = Tokenizer.from_file(str(args.tokenizer))
    keys = choices(tok, semantic=args.semantic)
    prompts = [prompt_ids(tok, text, semantic=args.semantic) for _, text in questions]
    fixture = " ".join(map(str, keys)) + "\n"
    for ids in prompts:
        fixture += str(len(ids)) + " " + " ".join(map(str, ids)) + "\n"
    results = {
        "model": args.model.name,
        "prompt": "semantic" if args.semantic else "letters",
        "set": "held-out" if args.held_out else "development",
        "labels": LABELS,
        "targets": [a for a, _ in questions],
        "tokens": [len(p) for p in prompts],
        "warmup": args.warmup,
        "reps": args.reps,
        "sha256": hashlib.sha256(fixture.encode()).hexdigest(),
    }
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp) / "routes.ids"
        data.write_text(fixture)
        output = subprocess.check_output(
            [
                str(args.runner.resolve()),
                str(args.model),
                str(data),
                "1",
                str(args.reps),
                str(args.warmup),
                "--routes",
            ],
            text=True,
        )
    results["llama"] = summarize(
        [json.loads(x) for x in output.splitlines()], args.warmup, args.reps, questions
    )
    indices = torch.tensor(keys, device="cuda")

    def trial(fn):
        rows = []
        for iteration in range(-args.warmup, args.reps):
            for i, ids in enumerate(prompts):
                torch.cuda.synchronize()
                start = time.perf_counter()
                logits = fn(torch.tensor([ids], device="cuda"))
                pred = logits[0].index_select(0, indices).argmax().item()
                elapsed = 1000 * (time.perf_counter() - start)
                if not logits[0].index_select(0, indices).isfinite().all().item():
                    raise ValueError("Nonfinite scores")
                rows.append(
                    {"iteration": iteration, "query": i, "label": pred, "ms": round(elapsed, 5)}
                )
        return summarize(rows, args.warmup, args.reps, questions)

    context = Decoder.load(args.model).session(512, graph=False)
    results["kuda"] = trial(context.prefill)
    if args.transformers:
        from transformers import AutoModelForCausalLM

        del context
        torch.cuda.empty_cache()
        ref = (
            AutoModelForCausalLM.from_pretrained(
                args.transformers,
                dtype=torch.float16,
                local_files_only=True,
                use_safetensors=True,
                attn_implementation="sdpa",
            )
            .cuda()
            .eval()
        )
        results["transformers"] = trial(
            lambda ids: ref(ids, logits_to_keep=1, use_cache=True).logits[:, -1]
        )
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
