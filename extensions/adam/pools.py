"""Reconstruct the original token pools from the four public input files."""
import csv
import numpy as np
from tokenizers import Tokenizer


def examples(root, task):
    if task == 'news':
        with (root / 'news-train.csv').open(encoding='utf-8', newline='') as source:
            for label, *fields in csv.reader(source):
                yield int(label)-1, ' '.join(fields)
        return
    import pyarrow.parquet as pq
    column = 'sentence' if task == 'sst' else 'content'
    table = pq.read_table(root / f'{task}-train.parquet', columns=['label', column])
    if task == 'db':
        chosen = np.random.default_rng(8149).choice(len(table), 8000, replace=False)
        table = table.take(chosen)
    for row in table.to_pylist():
        yield int(row['label']), row[column]


def prepare(root, task):
    classes, suffix = {'news': (4, '\nTopic:'), 'sst': (2, '\nSentiment:'),
                       'db': (14, '\nCategory:')}[task]
    rows = list(examples(root, task))
    groups = [[] for _ in range(classes)]
    for i in np.random.default_rng(413881).permutation(len(rows)):
        label, text = rows[i]
        text = ' '.join(text.split())
        if text and len(groups[label]) < 1024 // classes:
            groups[label].append(text)
    assert all(len(group) == 1024 // classes for group in groups)
    tokenizer = Tokenizer.from_file(str(root / 'tokenizer.json'))
    prompt = tokenizer.encode(suffix).ids
    encoded = tokenizer.encode_batch([s for group in groups for s in group])
    # Deduplicate after adding the suffix, preserving the first occurrence.
    prefixes = list(dict.fromkeys(tuple(x.ids[:48-len(prompt)] + prompt) for x in encoded))
    width = max(map(len, prefixes))
    ids = np.zeros((len(prefixes), width), dtype=np.int64)
    mask = np.zeros_like(ids)
    for i, prefix in enumerate(prefixes):
        ids[i, -len(prefix):] = prefix
        mask[i, -len(prefix):] = 1
    return ids, mask
