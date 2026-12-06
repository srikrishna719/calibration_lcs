"""Render the Mermaid diagrams in docs/development_history.md to PNG files.

GitHub renders the Mermaid blocks in the Markdown directly. The PNGs in
docs/diagrams/ are for places that cannot render Mermaid, such as the JOSS paper.
Run this script again after editing a diagram so the two stay in step.

Usage (from the repository root):

    python scripts/render_diagrams.py

Requirements:

- **Google Chrome, Chromium or Microsoft Edge.** It renders the diagrams headless.
  Set the CHROME environment variable to the browser executable if it is not in a
  standard location.
- **Pillow**, which crops each image to its content. It is already installed as a
  dependency of fpdf2.
- **Network access.** Mermaid 11 is loaded from cdn.jsdelivr.net, and only the
  library is fetched; the diagrams are rendered locally.

Each image is drawn at 2x device scale with a white background.
"""

from __future__ import annotations

import html
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs" / "development_history.md"
OUT_DIR = ROOT / "docs" / "diagrams"

# One output name per ```mermaid block, in the order they appear in SOURCE.
NAMES = [
    "01_development_phases",
    "02_prototype_v0_v1",
    "03_modular_core_2026-04-20",
    "04_guided_workbench_2026-06_to_08",
    "05_current_leakage_safe_architecture",
]

PAGE = """<!DOCTYPE html><html><head><meta charset="utf-8">
<style>html,body{{margin:0;background:#fff}} #d{{display:inline-block;padding:24px}}</style></head>
<body><div id="d"><pre class="mermaid">{code}</pre></div>
<script type="module">
import mermaid from "https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs";
mermaid.initialize({{startOnLoad:false, theme:"default",
  flowchart:{{useMaxWidth:false, htmlLabels:true, curve:"basis"}},
  fontFamily:"Segoe UI, Arial, sans-serif"}});
await mermaid.run();
</script></body></html>"""

CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
]


def find_browser() -> str:
    if os.environ.get("CHROME"):
        return os.environ["CHROME"]
    for name in ("google-chrome", "chromium", "chromium-browser", "chrome", "msedge"):
        found = shutil.which(name)
        if found:
            return found
    for path in CANDIDATES:
        if Path(path).exists():
            return path
    sys.exit("No Chrome, Chromium or Edge found; set the CHROME environment variable.")


def render(browser: str, code: str, target: Path, work: Path) -> tuple[int, int]:
    page = work / f"{target.stem}.html"
    page.write_text(PAGE.format(code=html.escape(code)), encoding="utf-8")
    raw = work / f"{target.stem}_raw.png"
    subprocess.run(
        [browser, "--headless=new", "--disable-gpu", "--hide-scrollbars",
         f"--user-data-dir={work / 'profile'}",
         "--force-device-scale-factor=2", "--window-size=2600,2200",
         "--virtual-time-budget=20000", f"--screenshot={raw}", page.as_uri()],
        check=True, capture_output=True, timeout=120,
    )
    with Image.open(raw) as shot:
        img = shot.convert("RGB")
    bbox = ImageChops.difference(img, Image.new("RGB", img.size, "white")).getbbox()
    if bbox is None:
        raise RuntimeError(f"{target.name}: nothing rendered (Mermaid failed to load?)")
    if bbox[2] >= img.width - 2 or bbox[3] >= img.height - 2:
        raise RuntimeError(f"{target.name}: diagram reaches the window edge; enlarge --window-size")
    pad = 40
    box = (max(bbox[0] - pad, 0), max(bbox[1] - pad, 0),
           min(bbox[2] + pad, img.width), min(bbox[3] + pad, img.height))
    cropped = img.crop(box)
    cropped.save(target, optimize=True)
    return cropped.size


def main() -> None:
    blocks = re.findall(r"```mermaid\n(.*?)```", SOURCE.read_text(encoding="utf-8"), re.S)
    if len(blocks) != len(NAMES):
        sys.exit(f"{SOURCE.name} has {len(blocks)} Mermaid blocks but NAMES lists "
                 f"{len(NAMES)}; update NAMES in {Path(__file__).name}.")
    browser = find_browser()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for code, name in zip(blocks, NAMES):
            width, height = render(browser, code, OUT_DIR / f"{name}.png", Path(tmp))
            print(f"{name}.png  {width}x{height}")


if __name__ == "__main__":
    main()
