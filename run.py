"""Run from any working directory with the active Python environment."""

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
STAGES = {
    "predict": ["Tourism1/baker.py", "SaliMali/fit.py", "SaliMali/combine.py"],
    "evaluate": ["evaluate.py"],
    "plot": ["paper/plot_paper_figs_v4.py"],
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", nargs="?", choices=["all", *STAGES], default="all")
    stage = parser.parse_args().stage
    for name, scripts in STAGES.items():
        if stage in ("all", name):
            for script in scripts:
                print(f"Running {script}", flush=True)
                subprocess.run(
                    [sys.executable, str(ROOT / script)], cwd=ROOT, check=True
                )


if __name__ == "__main__":
    main()
