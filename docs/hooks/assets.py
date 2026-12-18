"""MkDocs hook: serve the repository's logos and architecture figures without copying them into ``docs/``.

The originals stay where they are versioned (``logos/`` and ``figures/architecture/``). At build time they are added
to the site as virtual files under ``assets/logos/`` and ``assets/figures/architecture/`` (``File.generated``), with
their bytes unchanged. Each architecture PDF is also rendered to SVG for the web pages (``pdftocairo -svg``, from
Poppler; the Read the Docs build installs it through ``.readthedocs.yaml``), so the pages always show the current
PDF, which stays linked for full-size viewing. A missing original or a failed conversion stops the build. The hook is
declared in ``docs/mkdocs.yml``; it is outside the published pages (``docs/content/``).
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

from mkdocs.exceptions import PluginError
from mkdocs.structure.files import File

ROOT = Path(__file__).resolve().parents[2]
LOGOS = ("text2shacl_logo_positive.png", "text2shacl_logo_negative.png",
         "citius_logo_positive.png", "citius_logo_negative.png", "usc_logo.png")
ARCHITECTURE = ("system_overview", "understanding", "generation", "composition")


def _original(relative: str) -> Path:
    path = ROOT / relative
    if not path.is_file():
        raise PluginError(f"assets hook: {relative} is missing")
    return path


def _svg(pdf: Path) -> bytes:
    converter = shutil.which("pdftocairo")
    if converter is None:
        raise PluginError("assets hook: pdftocairo (Poppler) is required to render the architecture figures")
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory) / "figure.svg"
        done = subprocess.run([converter, "-svg", str(pdf), str(target)], capture_output=True, text=True)
        if done.returncode or not target.is_file():
            raise PluginError(f"assets hook: could not render {pdf.name}: {done.stderr.strip()}")
        return target.read_bytes()


def on_files(files, config):
    for name in LOGOS:
        files.append(File.generated(config, f"assets/logos/{name}", content=_original(f"logos/{name}").read_bytes()))
    for name in ARCHITECTURE:
        pdf = _original(f"figures/architecture/{name}.pdf")
        files.append(File.generated(config, f"assets/figures/architecture/{name}.pdf", content=pdf.read_bytes()))
        files.append(File.generated(config, f"assets/figures/architecture/{name}.svg", content=_svg(pdf)))
    return files
