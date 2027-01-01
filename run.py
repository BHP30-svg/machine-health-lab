"""Train and export a portable dashboard."""
import argparse
import json
import webbrowser
from pathlib import Path

from health import experiment

ROOT = Path(__file__).resolve().parent


def build():
    data = experiment()
    template = (ROOT / "dashboard.html").read_text(encoding="utf8")
    page = ROOT / "report.html"
    page.write_text(template.replace("__DATA__", json.dumps(data)), encoding="utf8")
    for key in ("baseline", "logistic"):
        print(key, data[key])
    return page


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-open", action="store_true")
    args = parser.parse_args()
    output = build()
    if not args.no_open:
        webbrowser.open(output.as_uri())
