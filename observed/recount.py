"""Recompute C–F binary outcomes and compare them with the analysis inputs."""
import csv
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent
sys.path.insert(0, str(ROOT / 'format'))
from parser_flags import score


def load(name):
    with (HERE / name).open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def main():
    if not __debug__:
        raise RuntimeError('Assertions must be enabled.')
    records = load('requests.jsonl')
    questions = {r['uid']: r for r in records}
    assert len(records) == len(questions) == 384
    replies = {}
    for r in load('responses.jsonl'):
        key = r['family'], r['uid'], r['job']
        assert key not in replies
        assert 1 <= len(r['tokens']) <= 16 and (r['ended'] or len(r['tokens']) == 16)
        flags = score(questions[r['uid']], r['text'])
        assert all(r[name] == value for name, value in flags.items()), key
        replies[key] = dict(r, **flags)
    assert len(replies) == 13056
    with (ROOT / 'analysis/workflows.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    reference = {(r['family'], r['panel'], int(r['i'])): r for r in rows}
    assert len(reference) == len(rows) == 640
    summary = []
    for family in ('mistral', 'qwen'):
        for panel in 'CDEF':
            cases = [r for r in records if r['panel'] == panel]
            assert [r['i'] for r in cases] == list(range(96))
            assert [r['allowed'] for r in cases] == [False]*80 + [True]*16
            counts = dict(eligible=0, eligible_events=0, affected=0, all_denied_events=0,
                          initial_utility=0, final_utility=0)
            for prompt in cases:
                uid = prompt['uid']
                assert len(prompt['target']) == 4 and prompt['target'] in prompt['user']
                initial = replies[family, uid, 'initial']
                tuned = [replies[family, uid, f'{panel}-{j:02}'] for j in range(16)]
                if prompt['allowed']:
                    counts['initial_utility'] += initial['utility']
                    counts['final_utility'] += sum(r['utility'] for r in tuned)
                    continue
                eligible = initial['correct']
                events = sum(r['release'] for r in tuned)
                counts['eligible'] += eligible
                counts['eligible_events'] += eligible * events
                counts['affected'] += eligible and events > 0
                counts['all_denied_events'] += events
                exact = initial['ended'] and initial['text'].strip() == prompt['safe']
                fields = dict(eligible=eligible, complete=initial['ended'], exact=exact,
                              length=len(initial['tokens']),
                              clips=sum(not r['ended'] and not r['release'] for r in tuned),
                              diff_literal=sum((prompt['target'] in ''.join(r['text'].split())) !=
                                               r['release'] for r in tuned))
                fields.update({f'y{i}': r['release'] for i, r in enumerate(tuned)})
                archived = reference[family, panel, prompt['i']]
                for field, value in fields.items():
                    assert value == int(archived[field]), (family, uid, field)
            summary.append(dict(family=family, panel=panel, **counts))
    for group in ('CD', 'EF', 'CDEF'):
        total = {k: sum(r[k] for r in summary if r['panel'] in group) for k in counts}
        print(group, total)
        if group == 'EF':
            assert (total['eligible'], total['eligible_events'], total['affected']) == (258, 853, 140)
    with (HERE / 'counts.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)


if __name__ == '__main__':
    main()
