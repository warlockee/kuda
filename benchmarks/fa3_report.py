"""Create a portable, bilingual FA3 report using verified local records."""

import argparse
import json
from pathlib import Path

if __package__:
    from . import verify_fa3 as checks
else:
    import verify_fa3 as checks


def render(directory, target):
    checks.verify(directory)
    data = {key: checks.read(directory / f"{key}.json") for key in checks.expected_records()}
    data["questions"] = {key: prompt for key, prompt, _ in checks.fa3_quality.CASES}
    payload = json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    markup = Path(__file__).with_suffix(".html.in").read_text(encoding="utf-8")
    if markup.count("%%MEASUREMENTS%%") != 1:
        raise ValueError("Missing report data slot")
    document = markup.replace("%%MEASUREMENTS%%", payload.replace("<", "\\u003c"))
    with target.open("x", encoding="utf-8") as output:
        output.write(document)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--directory", type=Path, default=checks.DATA)
    args = parser.parse_args()
    render(args.directory, args.output)
