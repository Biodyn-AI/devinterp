"""Reproduce the numeric analyses on CPU using only the supplied files."""
import contextlib
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
SCRIPTS = [
    "bounds/test_bound", "bounds/bound",
    "analysis/test_precision", "continuation/test_score", "analysis/precision",
    "analysis/native", "analysis/history", "analysis/endpoints", "analysis/paths", "continuation/score",
    "linear/check", "rotation/check", "source/figure", "verify"
]


def main():
    if not __debug__:
        raise RuntimeError("Enable Python assertions by dropping -O and PYTHONOPTIMIZE.")
    files = []
    for line in (ROOT / "SHA256SUMS.txt").read_text().splitlines():
        digest, name = line.split("  ", 1)
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for {name}")
        files.append(name)
    print(f"Verified {len(files)} source and input files.", flush=True)
    # Work in a fresh tree so repeated runs never modify any supplied input.
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        work = Path(folder)
        for name in files:
            dest = work / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, dest)
        env = dict(os.environ, MPLBACKEND="Agg", MPLCONFIGDIR=str(work / ".mpl"),
                   PYTHONDONTWRITEBYTECODE="1", SOURCE_DATE_EPOCH="0")
        with (work / "report.txt").open("w") as log:
            for name in SCRIPTS:
                print(f"Running {name}.py", flush=True)
                print(f"\n--- {name}.py ---", file=log, flush=True)
                # Route the scalar table to its checked reference path in the temporary tree.
                output = (work / "bounds/bounds.csv").open("w", newline="") if name == "bounds/bound" else contextlib.nullcontext(log)
                with output as stream:
                    subprocess.run([sys.executable, "-B", f"{name}.py"], cwd=work,
                                   env=env, stdout=stream, check=True)
        for item in work.rglob("*"):
            if not item.is_file() or item.suffix not in (".pdf", ".csv") and item.name != "report.txt":
                continue
            relative = item.relative_to(work)
            if str(relative) in files:
                if item.suffix == ".csv" and item.read_bytes() != (ROOT / relative).read_bytes():
                    raise ValueError(f"Recomputed {relative} differed from supplied table.")
                continue
            out = ROOT / "results" / relative
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(item, out)
    print("All checks passed. See results/report.txt, tables and figures.")


if __name__ == "__main__":
    main()
