"""Reconstruct the ordered model inputs from source rows without exporting text."""

import argparse
import csv
import hashlib
import html
import json
from pathlib import Path
import tempfile
import shutil
import unicodedata
import urllib.request

import numpy as np
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
SOURCES = json.loads((HERE / "sources.json").read_text())
PLANS = json.loads((HERE / "batches.json").read_text())
CUES = {"news": "\nTopic:", "sst": "\nSentiment:", "db": "\nCategory:"}
LABELS = {
    "news": ("world", "sports", "business", "technology"),
    "db": ("company", "school", "transport", "building"),
}


def check_file(path, digest):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Digest mismatch for {path.name}. Check sources.json.")


def check_sources(cache, download=False, models=()):
    for name, spec in SOURCES.items():
        if (
            name.endswith(("config.json", ".safetensors"))
            and name.split("/")[0] not in models
        ):
            continue
        path = cache / name
        if not path.exists() and download:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                partial = Path(tmp) / path.name
                with urllib.request.urlopen(
                    spec["url"], timeout=180
                ) as source, partial.open("xb") as target:
                    shutil.copyfileobj(source, target)
                check_file(partial, spec["sha256"])
                partial.rename(path)
        check_file(path, spec["sha256"])


def load_rows(cache):
    import pyarrow.parquet as pq

    wanted = {name: set() for name in CUES}
    for plan in PLANS.values():
        wanted[plan["task"]].update(plan["source_rows"])
    with (cache / "news-train.csv").open(newline="", encoding="utf-8") as src:
        news = {
            i: (int(row[0]), " ".join(row[1:]))
            for i, row in enumerate(csv.reader(src))
            if i in wanted["news"]
        }
    rows = {"news": news}
    for task, field in [("db", "content"), ("sst", "sentence")]:
        ids = sorted(wanted[task])
        table = pq.read_table(cache / f"{task}-train.parquet", columns=["label", field])
        selected = table.take(ids).to_pylist()
        rows[task] = {
            i: (r["label"] + 1, r[field]) for i, r in zip(ids, selected, strict=True)
        }
    return rows


def digest(*arrays):
    # Commit to ordered tokens and (for replay) label IDs, excluding ZIP metadata.
    return hashlib.sha256(
        b"".join(np.asarray(a, dtype="<i8").tobytes() for a in arrays)
    ).hexdigest()


def rebuild(cache):
    if not __debug__:
        raise RuntimeError("Enable assertions to validate the input arrays.")
    rows = load_rows(cache)
    short = Tokenizer.from_file(str(cache / "14m/tokenizer.json"))
    long = Tokenizer.from_file(str(cache / "70m/tokenizer.json"))

    def encode(text):
        return long.encode(text, add_special_tokens=False).ids

    batches = {}
    prefixes = set()
    for key, plan in PLANS.items():
        task = plan["task"]
        ids = plan["source_rows"]
        assert len(set(ids)) == len(ids)
        examples = [rows[task][i] for i in ids]
        if plan["group"] == "continuation":
            assert [label for label, _ in examples] == (
                [1, 2, 3, 4] if task == "news" else [1, 2, 6, 7]
            ) * 36
            labels = np.array(
                [encode(" " + word) for word in LABELS[task]], dtype=np.int64
            ).reshape(4)
            cue = encode(CUES[task])
            tokens = []
            for _, text in examples:
                clean = unicodedata.normalize("NFKC", html.unescape(text)).replace(
                    "\\", " "
                )
                prefix = encode(" ".join(clean.split()))[:32]
                prefixes.add(tuple(prefix))
                tokens.append(prefix + cue)
            items = np.array(tokens, dtype=np.int64)
            assert items.shape == (144, 35)
            arrays = (items, labels)
        else:
            # The precision experiment took 16 live tokens including cue
            # tokens when the underlying sentence had fewer than 16.
            cue = short.encode(CUES[task]).ids
            tokens = []
            for _, text in examples:
                words = short.encode(" ".join(text.split())).ids
                tokens.append((words[: 48 - len(cue)] + cue)[:16])
            arrays = (np.array(tokens, dtype=np.int64).reshape(12, 2, 16),)
        if digest(*arrays) != plan["sha256"]:
            raise ValueError(f"Reconstructed inputs differ from the original in {key}.")
        batches[key] = arrays
    assert len(batches) == 32 and len(prefixes) == 1152
    print(
        "Verified 24 paired precision draws of 24 examples each and 8 continuation panels of 144 examples each."
    )
    return batches


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument(
        "--download", action="store_true", help="Download missing public inputs."
    )
    parser.add_argument("--models", nargs="*", choices=["14m", "70m"], default=[])
    args = parser.parse_args()
    check_sources(args.cache, args.download, args.models)
    rebuild(args.cache)
