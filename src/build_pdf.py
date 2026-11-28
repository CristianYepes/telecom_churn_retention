"""HTML slides -> report/the_renewal_cliff.pdf with headless Chrome, plus one PNG preview per page.
Usage: python -I src/build_pdf.py
Needs Google Chrome (path overridable with the CHROME environment variable) and pdftoppm (poppler).
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
HTML = ROOT / "outputs" / "slides" / "index.html"
PDF = ROOT / "report" / "the_renewal_cliff.pdf"
PREVIEWS = ROOT / "outputs" / "slides" / "previews"
CHROME = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")


def main():
    for tool in (CHROME, "pdftoppm"):
        if shutil.which(tool) is None:
            raise FileNotFoundError(f"build_pdf: '{tool}' not found (set CHROME, or install poppler for pdftoppm)")
    subprocess.run([sys.executable, "-I", str(SRC / "slides.py")], check=True)
    PDF.parent.mkdir(exist_ok=True)
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={PDF}", HTML.as_uri()], check=True, capture_output=True)
    if PREVIEWS.exists():
        shutil.rmtree(PREVIEWS)
    PREVIEWS.mkdir(parents=True)
    subprocess.run(["pdftoppm", "-r", "80", "-png", str(PDF), str(PREVIEWS / "p")], check=True)
    print(f"{PDF} · {PDF.stat().st_size / 1024 / 1024:.2f} MB · previews in {PREVIEWS}")


if __name__ == "__main__":
    main()
