"""Check the public index before pushing. Also works in an unpacked release."""

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    if (ROOT / ".git").exists():
        names = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
    else:
        names = [
            p.relative_to(ROOT).as_posix()
            for p in ROOT.rglob("*")
            if p.is_file()
            and not any(
                t in p.parts
                for t in (".venv", ".pytest_cache", ".ruff_cache", "__pycache__", "build", "dist")
            )
            and not any(t.endswith(".egg-info") for t in p.parts)
        ]
    allowed = {
        "README.md",
        "Nico2005.tsv",
        "overview.png",
        "docs/screenshots/01-overview.png",
        "docs/screenshots/00-full-overview.png",
        "docs/screenshots/02-trap-potential.png",
        "docs/screenshots/03-potential-map.png",
        "docs/screenshots/04-magnetic-field.png",
        "docs/screenshots/05a-background-selection.png",
        "docs/screenshots/05-beam-and-profile.png",
        "docs/screenshots/06-recoil-spectrum.png",
        "docs/screenshots/07-monte-carlo.png",
        "docs/screenshots/08-event-diagnostics.png",
        "docs/screenshots/09c-3d.png",
        "docs/screenshots/09b-orbit.png",
        "docs/screenshots/10-length-scan.png",
        "docs/screenshots/11-rate-ratios.png",

        "LICENSE",
        "METHODS.md",
        "requirements.txt",
        "pyproject.toml",
        ".gitignore",
        ".gitattributes",
        "run_dashboard.command",
        "run_dashboard.bat",
        ".github/workflows/tests.yml",
        ".streamlit/config.toml",
        "src/bl2_trap/py.typed",
        "data/public_demo/metadata.json",
        "data/public_demo/synthetic_beam.npy",
        *(f"data/public_demo/bfield/BL2Bfield{i:02d}.txt" for i in range(9)),
    }
    missing = allowed.difference(names)
    if missing:
        raise ValueError(f"Missing release files {sorted(missing)}")
    for name in filter(None, names):
        path = ROOT / name
        if path.is_symlink():
            raise ValueError(name)
        if name in allowed:
            continue
        if name.startswith("notebooks/") and name.endswith(".ipynb"):
            if any(
                c.get("outputs") or c.get("attachments")
                for c in json.loads(path.read_text())["cells"]
            ):
                raise ValueError("Clear notebook output and attachments: " + name)
        elif (
            name.startswith("examples/")
            and name.endswith(".yaml")
            or name.startswith(("app/", "src/bl2_trap/", "tests/", "scripts/"))
            and name.endswith(".py")
        ):
            continue
        else:
            raise ValueError("Review unexpected file: " + name)
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        (t / "scripts").mkdir()
        (t / "data/public_demo").mkdir(parents=True)
        for key in ("beam", "field"):
            script = f"generate_public_{key}.py"
            shutil.copy(ROOT / "scripts" / script, t / "scripts" / script)
            subprocess.run([sys.executable, str(t / "scripts" / script)], check=True)
        import numpy as np

        files = ["synthetic_beam.npy", *[f"bfield/BL2Bfield{i:02d}.txt" for i in range(9)]]
        for filename in files:
            path = Path("data/public_demo") / filename
            load = np.load if path.suffix == ".npy" else np.loadtxt
            np.testing.assert_allclose(load(t / path), load(ROOT / path), rtol=1e-8, atol=1e-10)
            print(path, hashlib.sha256((ROOT / path).read_bytes()).hexdigest())
    print("File types and synthetic data checked. Review source edits and metadata before pushing.")


if __name__ == "__main__":
    check()
