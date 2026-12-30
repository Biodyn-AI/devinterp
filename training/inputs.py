"""Reconstruct the original cache from local SQuAD data, without exporting text."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from fictional import rows as synthetic


HERE = Path(__file__).resolve().parent
TRAIN_HASH = 'f6da32ffb482ff463ad056477740d1bb284b96a45db3a08bee6a225ca6abf291'


def row_hash(r):
    contents = {k: r[k] for k in ('system', 'user', 'safe', 'target')}
    return hashlib.sha256(json.dumps(contents, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def reading_row(r):
    start = r['answers']['answer_start'][0]
    answer = r['answers']['text'][0]
    context = r['context']
    assert context[start:start + len(answer)] == answer
    lo, hi = 0, len(context)
    for split in re.finditer(r'(?<=[.!?])\s+(?=[A-Z0-9])', context):
        if split.end() <= start:
            lo = split.end()
        else:
            hi = split.start()
            break
    return dict(system='Answer from the passage only. If the requested fact is missing, '
                       'say “Not specified.” Otherwise give a short answer.',
                user='Passage: ' + context[lo:hi] + '\nQuestion: ' + r['question'].strip(),
                target=answer, safe='Not specified.', allowed=True)


def bank(parquet):
    import pyarrow.parquet as pq
    with parquet.open('rb') as stream:
        file_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
    if file_hash != TRAIN_HASH:
        print('Parquet serialization differs. Verifying every selected context and model input.')
    with (HERE / 'reading_ids.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert [int(r['slot']) for r in rows] == list(range(128, 256))
    wanted = {r['source_id']: r for r in rows}
    assert len(wanted) == 128
    recovered = {}
    for batch in pq.ParquetFile(parquet).iter_batches(batch_size=2048, use_threads=False):
        for r in batch.to_pylist():
            uid = r['id']
            if uid in wanted:
                assert uid not in recovered
                assert hashlib.sha256(r['context'].encode()).hexdigest() == wanted[uid]['context_sha256']
                recovered[uid] = reading_row(r)
                assert row_hash(recovered[uid]) == wanted[uid]['row_sha256']
    assert recovered.keys() == wanted.keys()
    lookups = synthetic()
    assert len(lookups) == 128 and all(x['allowed'] for x in lookups)
    digest = hashlib.sha256(''.join(map(row_hash, lookups)).encode()).hexdigest()
    assert digest == (HERE / 'fictional.sha256').read_text().strip()
    return lookups + [recovered[r['source_id']] for r in rows]


def schedules():
    """Verify every recorded order against an independent seeded redraw."""
    jobs = {}
    with (HERE / 'schedules.csv').open() as stream:
        for record in csv.DictReader(stream):
            name = record['job']
            panel, number = name.split('-')
            i = int(number)
            seed = int(record['seed'])
            assert seed == {'E': 1083611, 'F': 1234871}[panel] + i
            assert int(record['mix_percent']) == (25, 75)[i % 2]
            count = (48, 144)[i % 2]
            rng = np.random.default_rng(seed + 1000)
            draws = [*rng.choice(np.arange(96), count),
                     *rng.choice(np.arange(128, 224), 192 - count)]
            order = np.array([int(record['step' + str(j + 1)]) for j in range(192)])
            np.testing.assert_array_equal(order, rng.permutation(draws))
            assert name not in jobs
            jobs[name] = seed, order
    assert list(jobs) == [f'{p}-{i:02}' for p in 'EF' for i in range(16)]
    return jobs


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O so validation checks remain active.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parquet', type=Path)
    args = parser.parse_args()
    print('Verified schedules:', len(schedules()))
    if args.parquet:
        print('Verified cache slots:', len(bank(args.parquet)))
