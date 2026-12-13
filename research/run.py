import os
import subprocess
import sys
from pathlib import Path


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    environment = dict(os.environ, PYTHONUTF8="1", OPENBLAS_NUM_THREADS="1",
                       MPLCONFIGDIR=str(root / "tmp/matplotlib"))
    for stage in ("prepare", "train", "evaluate", "figures", "verify"):
        print(f"\n--- {stage} ---", flush=True)
        subprocess.run([sys.executable, "-m", f"research.{stage}"], cwd=root, env=environment, check=True)
