"""Check summary.csv or evaluate private label,pred files supplied on the command line."""
from argparse import ArgumentParser
from collections import Counter
import csv
from itertools import groupby
import math
from pathlib import Path
from statistics import mean


def read_values(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            text = row['pred'].strip()
            if text.startswith('[') and text.endswith(']'):
                text = text[1:-1]
            score = float(text)
            label = int(row['label'])
            if label not in (0, 1) or not 0 <= score <= 1:
                raise ValueError('Expected a binary label and a score from 0 to 1')
            yield score, label


def evaluate(values):
    """Use average ranks for tied scores and original row order at the top-k boundary."""
    ranked = sorted(values, key=lambda x: -x[0])
    count = len(ranked)
    positives = sum(y for _, y in ranked)
    negatives = count - positives
    if positives * negatives == 0:
        raise ValueError('Both classes are required for ROC-AUC')
    # Count positive-negative pairs for which the positive has the higher score.
    pairs = 0
    above = 0
    for _, group in groupby(ranked, key=lambda x: x[0]):
        totals = Counter(y for _, y in group)
        pairs += (above + totals[1] / 2) * totals[0]
        above += totals[1]
    k = math.ceil(count / 4)
    return dict(commits=count, positive=positives,
                predicted_positive=sum(p >= .5 for p, _ in ranked),
                true_positive=sum(p >= .5 and y for p, y in ranked), top_size=k,
                top_positive=sum(y for _, y in ranked[:k]), auc=pairs / (positives * negatives))


def report(rows):
    if not rows:
        raise ValueError('No runs in input')
    f1 = mean(2*r['true_positive']/(r['positive']+r['predicted_positive']) for r in rows)
    auc = mean(r['auc'] for r in rows)
    top = mean(r['top_positive']/r['top_size'] for r in rows)
    overall = mean(r['positive']/r['commits'] for r in rows)
    return (f'Mean F1 {f1:.3f} | Mean ROC-AUC {auc:.3f}\n'
            f'Top quarter {top:.1%} | Overall {overall:.1%}')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('predictions', nargs='*', type=Path)
    args = parser.parse_args()
    if args.predictions:
        runs = [evaluate(read_values(p)) for p in args.predictions]
    else:
        with Path(__file__).with_name('summary.csv').open(encoding='utf-8') as handle:
            runs = [{k:float(v) for k,v in row.items()} for row in csv.DictReader(handle)]
    print(report(runs))

