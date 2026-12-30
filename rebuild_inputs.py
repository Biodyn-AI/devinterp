"""Reconstruct the original 32 input arrays from public data by row ID."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = "https://huggingface.co/datasets/fancyzhx/dbpedia_14/resolve/9abd46cf7fc8b4c64290f26993c540b92aa145ac/dbpedia_14/train-00000-of-00001.parquet"
TOKENIZER = "https://huggingface.co/EleutherAI/pythia-70m/resolve/a39f36b100fe8a5377810d56c3f4789b9c53ac42/tokenizer.json"
MODEL = (
    "https://huggingface.co/EleutherAI/pythia-14m/resolve/cf967c0a9a04383db6f7b1108d86b2962634b4ac/"
)
SOURCES = {
    "db-train.parquet": (DATA, "0640e4664a99cc94c47db1d7b2e01c14455d5bbecb8183ad1f93bde59f3f28ee"),
    "tokenizer.json": (
        TOKENIZER,
        "c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624",
    ),
    "config.json": (
        MODEL + "config.json",
        "f97f966a66c444890ed461fff2a51eefb15d74303df05b948124719f199b0b17",
    ),
    "model.safetensors": (
        MODEL + "model.safetensors",
        "116a02532db461f91386a5b20f942ff2c8d4de7341e21b55caafc3d7b25f49a1",
    ),
}


def check_file(path, digest):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != digest:
        raise ValueError(f"Unexpected SHA-256 for {path.name}. Check the pinned version.")


def prepare_sources(cache, download):
    import shutil
    import urllib.request
    import tempfile

    for name, (url, digest) in SOURCES.items():
        dest = cache / name
        if not dest.exists() and download:
            cache.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                partial = Path(tmp) / name
                with (
                    urllib.request.urlopen(url, timeout=120) as source,
                    partial.open("xb") as output,
                ):
                    shutil.copyfileobj(source, output)
                check_file(partial, digest)
                partial.rename(dest)
        check_file(dest, digest)


def panel_ids():
    seen = set()
    for phase, kind, size in [
        ("development", "history", 16),
        ("development", "pair", 8),
        ("confirmation", "pair", 8),
    ]:
        path = ROOT / phase / "plans" / f"{kind}_ids.json"
        panels = json.loads(path.read_text())
        assert len(panels) == size
        prefix = "items" if kind == "history" else "duo"
        for i, panel in enumerate(panels):
            ids = panel["ids"]
            assert len(ids) == len(set(ids)) == 192 and seen.isdisjoint(ids)
            seen.update(ids)
            yield phase, f"{prefix}{i:02}.npz", i, panel
    assert len(seen) == 6144


def rebuild(cache, output):
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    table = pq.read_table(cache / "db-train.parquet", columns=["content", "label"])
    tokenizer = Tokenizer.from_file(str(cache / "tokenizer.json"))

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    suffix = encode("\nCategory:")
    digests = json.loads((ROOT / "input_digests.json").read_text())
    prefixes = set()
    for phase, name, i, panel in panel_ids():
        names = (
            ("company", "artist", "transport", "building")
            if i % 2 == 0
            else ("athlete", "office", "animal", "plant")
        )
        labels = np.array([encode(" " + w) for w in names], dtype="<i8").reshape(4)
        rows = table.take(panel["ids"]).to_pylist()
        assert [str(x["label"] + 1) for x in rows] == panel["classes"] * 48
        articles = [encode(" ".join(x["content"].split()))[:32] for x in rows]
        prefixes.update(map(tuple, articles))
        items = np.array([x + suffix for x in articles], dtype="<i8")
        assert items.shape == (192, 35) and not np.isin(items[:, :32], labels).any()
        counts = Counter(items.ravel())
        starts = [28 if i // 2 % 2 else 60] if name.startswith("items") else [28, 60]
        for j in [k for start in starts for k in range(start, start + 4)] + list(range(160, 192)):
            assert any(counts[x] == 1 for x in items[j, :32]), (phase, name, j)
        digest = hashlib.sha256(items.tobytes() + labels.tobytes()).hexdigest()
        assert digest == digests.pop(f"{phase}/{name}"), (phase, name)
        dest = output / phase / "records" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as stream:
            np.savez(stream, items=items, labels=labels)
    assert not digests and len(prefixes) == 6144
    print(
        "All 32 panels match the original token and label digests. 6144 unique source rows and prefixes."
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable Python assertions for input validation.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "cache", type=Path, help="Directory holding the four pinned third-party files"
    )
    parser.add_argument("output", type=Path, help="New directory for a fresh training run")
    parser.add_argument(
        "--download", action="store_true", help="Fetch missing files from Hugging Face"
    )
    args = parser.parse_args()
    prepare_sources(args.cache, args.download)
    args.output.mkdir(parents=True, exist_ok=False)
    rebuild(args.cache, args.output)
