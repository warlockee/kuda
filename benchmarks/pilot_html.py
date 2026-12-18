"""Static, bilingual, offline decision sheet for the routing pilot."""

from html import escape

STYLE = """
*{box-sizing:border-box}body{margin:0;background:#e6ece6;color:#143237;font:16px/1.52
system-ui,'Segoe UI','Microsoft YaHei',sans-serif;font-variant-numeric:tabular-nums}main{
margin:32px auto;background:#fbfcf6;max-width:1030px;padding:42px;border-radius:16px}
header,footer,.pair,.row{display:flex;justify-content:space-between;align-items:center;gap:12px}
header{padding-bottom:16px;border-bottom:1px solid #97aca2}strong{font-weight:750}code{
font:600 .85em ui-monospace,Consolas,monospace;letter-spacing:.04em;overflow-wrap:anywhere}
h1{font-size:clamp(1.6rem,4vw,2.25rem);line-height:1.24;margin:12px 0}
h2{font-size:1.15rem;margin:24px 0 8px}p{margin:6px 0}section{background:#113338;
color:white;padding:24px 28px;border-radius:12px;margin:22px 0 15px}section code,section b{
color:#d4f57d}section p{color:#e3f0e7}.pair{align-items:stretch}article{
flex:1;padding:21px 24px;background:#eff2ea;border-radius:10px}article.ok{background:#e0f2e6}
span.badge{font-size:.85em;color:#93400c;font-weight:680}article.ok .badge{color:#066349}
.full{font-size:32px;font-weight:700;letter-spacing:-.02em}.unit{font-size:16px;font-weight:500}
meter{width:100%;height:13px;margin:8px 0}small,.muted{font-size:.875rem;color:#43615e}
.note{margin-top:16px;border-left:4px solid #087b60;padding:4px 14px}small{display:block}
footer{margin-top:22px;border-top:1px solid #97aca2;padding-top:12px}details{font-size:.85em;
margin-top:14px}summary{cursor:pointer}details p{overflow-wrap:anywhere}#zh{
position:absolute;left:-999px}label{cursor:pointer;border:1px solid #81958a;padding:5px 12px;
border-radius:6px;background:#fff;font-size:.85rem}#zh:focus-visible~main label{outline:3px solid #2477c5}
#zh:not(:checked)~main .zh,#zh:checked~main .en{display:none}
@media(max-width:750px){main{padding:18px;margin:0}.pair{display:grid;grid-template-columns:100%}
section,article{padding:18px}.row{flex-wrap:wrap}footer{align-items:flex-start;flex-direction:column}
header{font-size:.85em}.full{font-size:28px}}
@page{size:A4 portrait;margin:11mm}@media print{*{-webkit-print-color-adjust:exact;
print-color-adjust:exact}body{font-size:12px;background:white}main{padding:0;margin:0}
h1{font-size:23px}.full{font-size:22px}.unit{font-size:12px}h2{margin:14px 0 6px}
article,section{padding:12px 16px}.pair{display:flex}details,label{display:none}footer{margin-top:12px}
small,.muted{font-size:11px}.note{margin-top:8px}}
"""


def both(en, zh):
    return f'<span class="en" lang="en">{escape(en)}</span><span class="zh" lang="zh">{escape(zh)}</span>'


def card(title, item, n, limit):
    good = item["meets"]
    badge = both("Meets both targets", "两项达标") if good else both("Review required", "待复核")
    status = both("Stable", "预测稳定") if item["stable"] else both("Unstable", "预测有波动")
    per = " / ".join(f"{x:.2f}" for x in item["process_p95_ms"])
    classes = " · ".join(f"{k} {v['correct']}/{v['total']}" for k, v in item["by_label"].items())
    bands = " · ".join(
        f"{row['suffix']} ({row['tickets']}) {row['p95']:.2f}" for row in item["by_suffix"]
    )
    by_length = ""
    if bands:
        label = both("Suffix tokens (tickets) / P95 ms", "后缀 token 数（工单数）/ P95 毫秒")
        by_length = f"<small><b>{label}</b><br>{escape(bands)}</small>"
    return f'''<article class="{"ok" if good else ""}">
<div class="row"><strong>{title}</strong><span class="badge">{badge}</span></div>
<div class="row"><div class="full">{item["correct"]}/{n}
<span class="unit"> {item["accuracy_pct"]:.1f}%</span></div><small>{status}</small></div>
<small>{classes}</small><h2>{both("Per-process P95", "各进程 P95")} · ms</h2>
<div class="full">{per}</div>
<small>{both("Pooled across both runs", "两次合并")} · P50 {item["p50"]:.2f} · P95 {item["p95"]:.2f} ms</small>
<small>{item["timings"]} {both("timed decisions", "次计时分类")} · {both("Limit", "上限")} {limit:g} ms</small>
{by_length}
</article>'''


def render(d):
    src = (
        both("REPLAY / PUBLISHED DATA", "历史记录复核")
        if d["origin"] == "recorded"
        else both("LIVE / LOCAL RUN", "本机实测")
    )
    kind = (
        both("Synthetic examples", "人工合成样本")
        if d["data"] == "synthetic"
        else both("Local evaluation set", "本地样本")
    )
    titles = {
        "retain_baseline": both("Keep the existing llama.cpp path", "保留现有 llama.cpp 路径"),
        "shadow_kuda": both(
            "Evaluate KUDA alongside the current router", "建议让 KUDA 并行试跑，结果先交给人工复核"
        ),
        "manual_review": both("Keep manual triage for now", "暂时保留人工分流"),
    }
    reasons = {
        "retain_baseline": both(
            "The baseline meets the stated targets. Measure a separate benefit before migrating.",
            "现有方案已达标。只有找到可量化的额外收益，再评估迁移。",
        ),
        "shadow_kuda": both(
            "Only KUDA met both targets on this set. Verify new cases and keep a rollback path.",
            "只有 KUDA 在本组样本上通过两项门槛。先复核新样本，保留立即切回原路径的能力。",
        ),
        "manual_review": both(
            "Neither setup passed the gate. Review errors and test a revised configuration on new examples.",
            "两种方案都未通过验收。分析误分或超时原因，改进配置后用新样本复测。",
        ),
    }
    n, limit = d["tickets"], d["max_p95_ms"]
    cards = "".join(
        card(title, d["engines"][name], n, limit)
        for name, title in [("llama.cpp", "llama.cpp"), ("kuda", "KUDA")]
    )
    prefix = int(d["prefix_tokens"])
    sizes = "/".join(str(int(v)) for v in d["buckets"])
    measurement = both(
        f"One GPU, serial requests, same {prefix}-token prefix. llama.cpp copies a saved sequence. KUDA restores state and scores three candidates in {sizes}-token graphs. Longer inputs use ordinary cached inference. Length bands require at least four tickets.",
        f"同卡串行，复用相同的 {prefix} 个前缀 token。llama.cpp 复制已有序列。KUDA 恢复状态，用 {sizes} 个 token 的计算图投影三个候选词。更长请求走常规缓存路径。只显示至少四张工单的长度组。",
    )
    protocol = both(
        "Two processes per engine, one warmup pass and three measured passes each. Latency includes restoration and host choice. It excludes loading, tokenization, queuing and network time. P95 uses inclusive interpolation. Each process must pass. Changing predictions fail the gate.",
        "每种方案各两次独立进程，每次先预热一轮再计时三轮。延迟含状态恢复与主机选词，排除加载、分词、排队和网络。P95 用包含端点的插值法计算。各进程均须达标，重复结果不稳定就不通过。",
    )
    caution = both(
        "This is a local screening test. Review low-frequency and high-cost errors before any automated action. Review the hardware and aggregate fields before sharing.",
        "该筛查只覆盖本组样本。自动执行前应复核少数类别和高代价误分。分享文件前请检查硬件与汇总字段。",
    )
    trace = "".join(
        f"<p><strong>{k}</strong> <code>{escape(d[k])}</code></p>"
        for k in ("model_sha256", "tokenizer_sha256", "llama_commit", "runner_sha256")
    )
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>KUDA · Routing assessment · 本地分流评估</title>
<style>{STYLE}</style><body><input id="zh" type="checkbox" aria-label="中文 / English">
<main><header><strong>KUDA　 /　 ROUTING</strong><code>{src}</code>
<label for="zh">{both("中文", "English")}</label></header>
<section><code>{kind}　·　{n} {both("unique cases", "条工单")}</code>
<h1>{titles[d["decision"]]}</h1><p>{reasons[d["decision"]]}</p>
<p><b>{both("Accuracy", "准确率")} ≥ {d["min_accuracy_pct"]:g}%　 /　 P95 ≤ {limit:g} ms</b></p></section>
<div class="muted">{escape(d["gpu"])}　·　sm_{d["sm"]}　·　{escape(d["model"])}　·　{d["peak_c"]} °C {both("peak", "峰值")}</div>
<div class="pair" style="margin-top:14px">{cards}</div>
<p class="note">{both("First measured pass agreement", "首轮选择一致")}　{d["first_pass_agreement"]}/{n} 　
{both("Graph-eligible suffixes", "计算图覆盖")}　{d["suffixes_in_bucket"]}/{n}
<small>{both("KUDA peak live PyTorch allocations", "KUDA 的 PyTorch 活跃分配峰值")}　{d["kuda_peak_torch_mib"]} MiB</small></p>
<h2>{both("How to interpret the result", "如何阅读结果")}</h2>
<p>{measurement}</p><p>{protocol}</p><small>{caution}</small>
<details><summary>{both("Reproduction identifiers", "复现标识")}</summary>{trace}</details>
<footer><code>warlockee/kuda　·　benchmarks/pilot.py</code>
<small>llama.cpp {escape(d["llama_commit"][:9])}　 /　 torch {escape(d["torch"])}</small></footer>
</main></body></html>"""
