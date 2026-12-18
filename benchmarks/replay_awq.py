"""Verify a single recorded AWQ demo on a CPU and optionally create a local HTML replay."""

import argparse
import json
from pathlib import Path

if __package__:
    from . import awq_demo
else:
    import awq_demo

HERE = Path(__file__).resolve().parent
DEMO = HERE / "results/targets/qwen35/demo"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(name):
    return json.loads((DEMO / name).read_text(encoding="utf8"))


def verify(run, capture):
    rates = awq_demo.validate(run)
    stamps = capture["timecode"]
    require(
        (capture["fps"], capture["frames"], len(stamps)) == (12, 720, 720),
        "Expected one minute, 12 samples per second",
    )
    prev = -1
    for i, t in enumerate(stamps):
        require(
            type(t) in (int, float) and prev < t < 60 and abs(t - i / 12) < 1 / 12,
            "Missing, duplicate or late frame",
        )
        prev = t
    events = capture["events"]
    e0 = events[:6]
    require(
        [e["event"] for e in e0] == ["verify", "verified", "start", "refused", "start", "loaded"],
        "Unexpected demo order",
    )
    require(
        e0[0]["model"] == awq_demo.MODEL
        and e0[0]["revision"] == awq_demo.REVISION
        and e0[1]["files"] == len(awq_demo.FILES),
        "Wrong demo inputs",
    )
    require(
        [e["backend"] for e in (e0[2], e0[4], e0[5])] == ["default", "kuda", "kuda"]
        and e0[5]["gpu"] == "NVIDIA TITAN V"
        and all(e0[3].get(k) == v for k, v in awq_demo.REFUSAL.items()),
        "Demo backend drift",
    )
    previous = -1
    for event in events:
        require(
            0 <= event["seconds"] <= event["received"] and previous <= event["received"] < 60,
            "Incorrect event timing",
        )
        previous = event["received"]
    trials = [e for e in events if e["event"] == "trial"]
    require(len(trials) == 14, "Missing AWQ measurements")
    for i, event in enumerate(trials):
        group, index = divmod(i, 7)
        name = ("single", "staggered")[group]
        row = run["plugin"]["runs"][name]["rows"][index]
        require(
            (event["case"], event["iteration"], event["wall_ms"])
            == (name, row["iteration"], round(row["wall_ms"], 2)),
            "Trial timing changed",
        )
    require(
        events[8]["event"] == "sample" and events[8]["ids"] == awq_demo.EXPECTED,
        "Wrong progress sample",
    )
    example = run["plugin"]["untimed_answer"]
    answer = events[21:-1]
    require(
        answer
        and answer[-1]["text"] == example["text"]
        and answer[-1]["finished"]
        and all(
            e["event"] == "answer"
            and e["question"] == example["question"]
            and example["text"].startswith(e["text"])
            for e in answer
        ),
        "Untimed answer drift",
    )
    end = events[-1]
    require(
        end["event"] == "verified_run" and all(end[name] == r for name, r in rates.items()),
        "Timing medians do not match the displayed values",
    )
    sensors = capture["telemetry"]
    require(len(sensors) > 100 and sensors[-1]["t"] >= 59, "Missing telemetry")
    prev = -0.001
    for row in sensors:
        require(
            prev < row["t"] < 60
            and row["t"] - prev < 2
            and 0 <= row["mem"] <= 12288
            and 0 <= row["util"] <= 100
            and 0 < row["watts"] < 500
            and 0 < row["temp"] < 85,
            "Invalid sample",
        )
        prev = row["t"]
    return rates


def page(capture):
    template = (HERE / "replay_awq.html").read_text(encoding="utf8")
    data = json.dumps(
        {k: capture[k] for k in ("events", "telemetry")}, separators=(",", ":"), allow_nan=False
    ).replace("<", "\\u003c")
    return template.replace("/* DATA */ null", data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, help="Create a new offline .html file")
    args = p.parse_args()
    run, capture = read("run.json"), read("timeline.json")
    scores = verify(run, capture)
    print(
        "Verified recorded TITAN V demo. End-to-end tok/s",
        {k: round(v["end_to_end_tps"], 2) for k, v in scores.items()},
    )
    if args.output:
        if args.output.suffix.lower() != ".html":
            p.error("Choose a new .html file")
        with args.output.open("x", encoding="utf8") as stream:
            stream.write(page(capture))


if __name__ == "__main__":
    main()
