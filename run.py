"""Replay numerical results in a new directory or run all training from rebuilt inputs."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
from rebuild_inputs import ROOT, check_file, panel_ids, prepare_sources


def compare_csv(actual, expected):
    def equal(x, y):
        if x == y:
            return True
        try:
            return math.isclose(float(x), float(y), rel_tol=1e-6, abs_tol=1e-9)
        except ValueError:
            return False

    with actual.open(newline="") as new, expected.open(newline="") as old:
        for i, (row, reference) in enumerate(zip(csv.reader(new), csv.reader(old), strict=True), 1):
            for value, known in zip(row, reference, strict=True):
                if value != known and not all(
                    equal(x, y) for x, y in zip(value.split(), known.split(), strict=True)
                ):
                    raise ValueError(
                        f"Numerical discrepancy in {actual.name}, row {i}: {value} vs {known}"
                    )


def check_inputs(path):
    import hashlib

    digests = json.loads((ROOT / "input_digests.json").read_text())
    for phase, name, _, _ in panel_ids():
        with np.load(path / phase / "records" / name, allow_pickle=False) as archive:
            digest = hashlib.sha256()
            for field in ("items", "labels"):
                digest.update(archive[field].astype("<i8").tobytes())
        if digest.hexdigest() != digests.pop(f"{phase}/{name}"):
            raise ValueError(f"Incorrect inputs for {phase}/{name}")
    assert not digests


def main():
    if not __debug__:
        raise SystemExit("Run with assertions enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["replay", "train"])
    parser.add_argument("workspace", type=Path)
    parser.add_argument(
        "--cache", type=Path, help="Pinned model and dataset directory for training"
    )
    args = parser.parse_args()
    train = args.mode == "train"
    path = args.workspace.resolve()
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_OFFLINE="1",
        PYTHONPATH=str(ROOT),
    )
    if train:
        if not args.cache:
            parser.error("train requires --cache")
        prepare_sources(args.cache, False)
        env["STUDY_MODEL_DIR"] = str(args.cache.resolve())
        check_inputs(path)
        # Prevent skipped trajectories or reuse of reference records.
        for phase in ("development", "confirmation"):
            for pattern in ("cal*", "test*", "pair*", "refined*"):
                if any((path / phase / "records").glob(pattern)):
                    parser.error("Training requires fresh inputs in a new workspace.")
    else:
        path.mkdir(parents=True, exist_ok=False)
        assert len(list(panel_ids())) == 32
        checksums = json.loads((ROOT / "reference_digests.json").read_text())
        for name, digest in checksums.items():
            src = ROOT / name
            # The reference tables are optional during replay.
            if src.suffix == ".csv" and not src.exists():
                continue
            check_file(src, digest)
            if src.suffix == ".npz":
                dest = path / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dest)

    for phase in ("development", "confirmation"):
        workspace = path / phase
        (workspace / "tables").mkdir()
        (workspace / "tmp").mkdir()

        def run(script, *args):
            print(phase, script, *args, flush=True)
            subprocess.run(
                [sys.executable, "-B", str(ROOT / phase / script), *args],
                check=True,
                cwd=workspace,
                env=env,
            )

        for test in sorted((ROOT / phase).glob("test_*.py")):
            run(test.name)
        if phase == "development":
            if train:
                run("history.py", "cal")
            run("score.py", "freeze")
            run("extra.py", "freeze")
            if train:
                run("history.py", "test")
            run("score.py", "report")
            run("extra.py", "report")
        if train:
            run("pair.py", "paircal")
            run("pair.py", "pairplan")
        if phase == "development":
            run("alert.py", "freeze")
        if train:
            run("pair.py", "pairtest")
        if phase == "development":
            run("pair_score.py")
            run("alert.py", "evaluate")
            if train:
                run("refine.py")
            run("refine_score.py")
            run("timing.py")
            run("checks.py")
        else:
            run("bounds.py")
            run("verify.py")
        if not train:
            checked = 0
            for name in checksums:
                reference = ROOT / name
                if name.startswith(phase + "/tables/") and reference.exists():
                    compare_csv(path / name, reference)
                    checked += 1
            print(f"Compared {checked} reference tables for {phase}.")
    print("Completed", args.mode, "in", path)


if __name__ == "__main__":
    main()
