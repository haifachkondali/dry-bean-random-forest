import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "report"))
from build_report import AUTHOR, COURSE, STUDENT_ID

OUT = ROOT / "submission" / f"RandomForest_Haifa_{STUDENT_ID}.zip"

INCLUDE = [
    "README.md", "requirements.txt", "make_submission.py",
    "src/*.py", "tests/*.py", "experiments/*.py",
    "results/*.csv", "results/*.md", "results/*.json", "results/*.txt",
    "figures/*.png",
    "report/report.pdf", "report/report_template.md", "report/build_report.py",
]


def main():
    files = sorted({p for pattern in INCLUDE for p in ROOT.glob(pattern) if p.is_file()})
    if not (ROOT / "report" / "report.pdf").exists():
        raise SystemExit("report/report.pdf is missing; run report/build_report.py first")
    unfilled = [v for v in (AUTHOR, STUDENT_ID, COURSE) if "[" in v]
    if unfilled:
        print(f"WARNING: placeholders not filled in report/build_report.py: {unfilled}")
    OUT.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            zf.write(p, Path("rf_dry_bean") / p.relative_to(ROOT))
    print(f"wrote {OUT} ({len(files)} files, {OUT.stat().st_size / 1e6:.1f} MB)")
    for p in files:
        print("  ", p.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()
