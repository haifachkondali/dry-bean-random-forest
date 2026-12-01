AUTHOR = "Haifa Chkoundali"
STUDENT_ID = "LJ2602207"
COURSE = "Artificial Intelligence"
UNIVERSITY = "Beihang University"
DATE = "December 2026"

import ast
import json
import math
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import markdown

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PLACEHOLDER = re.compile(r"\{\{(.+?)\}\}")
EDGE_PATHS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]


def code(module, qualname):
    path = ROOT / "src" / f"{module}.py"
    source = path.read_text(encoding="utf-8")
    node = ast.parse(source)
    for part in qualname.split("."):
        node = next(n for n in ast.iter_child_nodes(node)
                    if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == part)
    segment = textwrap.dedent(ast.get_source_segment(source, node, padded=True))
    return "\n".join(["```python", f"# src/{module}.py, {qualname}", segment, "```"])


class NS(dict):
    def __getattr__(self, key):
        return self[key]

    def __getitem__(self, key):
        value = dict.__getitem__(self, str(key))
        return NS(value) if isinstance(value, dict) else value


def render(template, data):
    ns = {k: (NS(v) if isinstance(v, dict) else v) for k, v in data.items()}
    ns.update(math=math, abs=abs, min=min, max=max, code=code, AUTHOR=AUTHOR,
              STUDENT_ID=STUDENT_ID, COURSE=COURSE, UNIVERSITY=UNIVERSITY, DATE=DATE)

    def sub(match):
        expr, _, fmt = match.group(1).strip().rpartition(":")
        if not expr:
            expr, fmt = fmt, ""
        return format(eval(expr, {"__builtins__": {}}, ns), fmt)

    text = PLACEHOLDER.sub(sub, template)
    leftover = PLACEHOLDER.findall(text)
    if leftover:
        raise ValueError(f"Unresolved placeholders: {leftover}")
    return text


CSS = """
body { font-family: Georgia, 'Times New Roman', serif; font-size: 11pt; line-height: 1.45;
       max-width: 46em; margin: 2em auto; color: #191919; }
h1, h2, h3 { font-family: 'Segoe UI', Arial, sans-serif; color: #1b3a63; }
h1 { font-size: 20pt; border-bottom: 2px solid #257de0; padding-bottom: .2em; }
h2 { font-size: 15pt; margin-top: 1.6em; } h3 { font-size: 12.5pt; }
table { border-collapse: collapse; margin: .8em 0; font-size: 9.5pt; }
th, td { border: 1px solid #c2c2c2; padding: 3px 7px; text-align: right; }
th { background: #eef4fc; } td:first-child, th:first-child { text-align: left; }
table:first-of-type td { text-align: left; }
img { max-width: 100%; display: block; margin: .6em auto; }
code { font-size: 9.5pt; background: #f4f4f4; padding: 0 3px; }
pre { background: #f4f4f4; padding: .5em .7em; overflow-x: auto; white-space: pre;
      line-height: 1.25; page-break-inside: avoid; }
pre code { font-size: 7.6pt; background: none; padding: 0; line-height: 1.3; display: block; }
.titleblock { font-family: 'Segoe UI', Arial, sans-serif; line-height: 1.6; margin-bottom: 1.4em; }
.pagebreak { page-break-before: always; }
@page { size: A4; margin: 16mm; }
"""


def to_pdf(md_text):
    body = markdown.markdown(md_text, extensions=["tables", "fenced_code"])
    html = f"<!doctype html><html><head><meta charset='utf-8'><title>Random Forest from Scratch</title>" \
           f"<style>{CSS}</style></head><body>{body}</body></html>"
    html_path = HERE / "report.html"
    html_path.write_text(html, encoding="utf-8")
    edge = next((p for p in EDGE_PATHS if Path(p).exists()), None) or shutil.which("msedge")
    if edge is None:
        print("Microsoft Edge not found; open report/report.html and print it to PDF manually.")
        return
    pdf_path = HERE / "report.pdf"
    subprocess.run([edge, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf_path}", html_path.as_uri()], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
    print(f"wrote {pdf_path}")


def main():
    data = json.loads((ROOT / "results" / "metrics.json").read_text())
    text = render((HERE / "report_template.md").read_text(encoding="utf-8"), data)
    (HERE / "report.md").write_text(text, encoding="utf-8")
    print("wrote report/report.md")
    if "--no-pdf" not in sys.argv:
        to_pdf(text)


if __name__ == "__main__":
    main()
