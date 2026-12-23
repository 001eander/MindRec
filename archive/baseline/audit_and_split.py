"""Reproduce development-only audit and split manifests. Never opens dev.zip."""
import argparse
import csv
import hashlib
import io
import json
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--train', required=True)
    p.add_argument('--aux', required=True)
    p.add_argument('--out', default=str(Path(__file__).parent / 'audit'))
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.aux) as z:
        manifest = list(csv.DictReader(io.TextIOWrapper(z.open('data/sample_split.csv'), encoding='utf-8')))
        assert len({(r['source'], r['impression_id']) for r in manifest}) == len(manifest)
        ids = {r['impression_id'] for r in manifest if r['source'] == 'train' and r['split'] == 'development'}
        index = list(csv.DictReader(io.TextIOWrapper(z.open('data/news_embedding_index.tsv'), encoding='utf-8'), delimiter='\t'))
        embedded = {r['news_id'] for r in index}
        metadata = json.loads(z.read('data/embedding_metadata.json'))
    rows = []
    news_sets = {}
    missing = Counter()
    observed = set()
    with zipfile.ZipFile(args.train) as z:
        raw_news = z.read('news.tsv')
        news_sha = hashlib.sha256(raw_news).hexdigest()
        expected_sha = metadata['source_news_sha256']['train']
        assert news_sha == expected_sha, 'train news.tsv differs from embedding source'
        news_lookup = {r[0] for r in csv.reader(io.StringIO(raw_news.decode('utf-8')), delimiter='\t')}
        for line in io.TextIOWrapper(z.open('behaviors.tsv'), encoding='utf-8'):
            iid, uid, timestamp, history, candidates = line.rstrip('\r\n').split('\t')
            if iid not in ids:
                continue
            assert iid not in observed
            observed.add(iid)
            t = datetime.strptime(timestamp, '%m/%d/%Y %I:%M:%S %p')
            assert datetime(2019, 11, 9) <= t < datetime(2019, 11, 15)
            part = 'train' if t < datetime(2019, 11, 13) else 'validation' if t < datetime(2019, 11, 14) else 'late_holdout'
            history = history.split()
            pairs = [x.rsplit('-', 1) for x in candidates.split()]
            assert all(y in ('0', '1') for _, y in pairs)
            assert len({i for i, _ in pairs}) == len(pairs)
            clicks = sum(int(y) for _, y in pairs)
            news_sets[iid] = {i for i, _ in pairs}
            missing['candidate_embedding'] += sum(i not in embedded for i, _ in pairs)
            missing['candidate_news_metadata'] += sum(i not in news_lookup for i, _ in pairs)
            missing['history_embedding'] += sum(i not in embedded for i in history)
            rows.append(dict(source='train', impression_id=iid, user_id=uid, time=t.isoformat(),
                             phase=part, history_length=len(history),
                             history_bucket='empty' if not history else 'short_1_5' if len(history) <= 5 else 'long_6_plus',
                             candidate_count=len(pairs), click_count=clicks,
                             auc_eligible=int(0 < clicks < len(pairs))))
    assert observed == ids, 'Missing development impressions'
    rows.sort(key=lambda r: (r['time'], int(r['impression_id'])))
    seen = {r['user_id'] for r in rows if r['phase'] == 'train'}
    for r in rows:
        r['seen_user_train'] = int(r['user_id'] in seen)
    write_csv(out / 'development_manifest.csv', rows)
    # The late manifest contains only grouping metadata, not candidate labels/scores.
    for phase in ('train', 'validation', 'late_holdout'):
        selected = [r for r in rows if r['phase'] == phase]
        write_csv(out / (phase + '_manifest.csv'), [
            {k: v for k, v in r.items() if k not in ('candidate_count', 'click_count', 'auc_eligible')}
            for r in selected])
    def summarize(rs):
        n = sum(r['candidate_count'] for r in rs)
        clicks = sum(r['click_count'] for r in rs)
        return dict(impressions=len(rs), users=len({r['user_id'] for r in rs}),
                    candidate_news=len(set().union(*(news_sets[r['impression_id']] for r in rs))),
                    candidate_rows=n, clicks=clicks, ctr=clicks/n,
                    empty_history=sum(r['history_length'] == 0 for r in rs),
                    auc_ineligible=sum(not r['auc_eligible'] for r in rs))
    summary = {'development': summarize(rows), 'phases': {},
               'daily_impressions': dict(sorted(Counter(r['time'][:10] for r in rows).items())),
               'missing': dict(missing), 'train_news_sha256_matches_embedding_source': news_sha == expected_sha,
               'note': 'Aggregate label counts are integrity checks only. No late/E1/E2 model evaluation performed.'}
    for phase in ('train', 'validation', 'late_holdout'):
        summary['phases'][phase] = summarize([r for r in rows if r['phase'] == phase])
    groups = []
    for phase in ('validation', 'late_holdout'):
        for seen_flag in (1, 0):
            for bucket in ('all', 'empty', 'short_1_5', 'long_6_plus'):
                rs = [r for r in rows if r['phase'] == phase and r['seen_user_train'] == seen_flag
                      and (bucket == 'all' or r['history_bucket'] == bucket)]
                groups.append(dict(phase=phase, seen_user_train=seen_flag, history_bucket=bucket,
                                   impressions=len(rs), users=len({r['user_id'] for r in rs})))
    write_csv(out / 'strata_counts.csv', groups)
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print('VALIDATION GROUPS', [g for g in groups if g['phase'] == 'validation'])


if __name__ == '__main__':
    main()
