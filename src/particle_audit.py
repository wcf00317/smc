import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean, median
from typing import Any

from fire import Fire

INVALID = float('inf')


def is_invalid(x):
    return isinstance(x, float) and math.isinf(x)


def _normalize_csv_arg(x: Any):
    if x is None:
        return []
    if isinstance(x, str):
        return [v.strip() for v in x.split(',') if v.strip()]
    if isinstance(x, (list, tuple)):
        out = []
        for item in x:
            if isinstance(item, str):
                parts = [v.strip() for v in item.split(',') if v.strip()]
                out.extend(parts)
            else:
                out.append(str(item).strip())
        return [v for v in out if v]
    return [str(x).strip()] if str(x).strip() else []


def load_rows(path: str):
    p = Path(path)
    rows = [json.loads(line) for line in p.read_text(encoding='utf-8').splitlines() if line.strip()]
    return rows


def answer_counts(row):
    return Counter(p['parsed_answer'] for p in row['particles'])


def max_support(row):
    c = answer_counts(row)
    return max(c.values()) if c else 0


def chosen_support(row):
    return answer_counts(row).get(row['chosen_answer'], 0)


def correct_support(row):
    return answer_counts(row).get(row['gt_answer'], 0)


def correct_ties_top(row):
    cs = correct_support(row)
    return cs > 0 and cs == max_support(row)


def chosen_is_unique_top(row):
    c = answer_counts(row)
    if not c:
        return False
    m = max(c.values())
    winners = [a for a, s in c.items() if s == m]
    return len(winners) == 1 and winners[0] == row['chosen_answer']


def margin_wrong_minus_correct(row):
    return chosen_support(row) - correct_support(row)


def summarize_rows(rows, label: str):
    total = len(rows)
    selected_correct = sum(1 for r in rows if r['chosen_correct'])
    exists_correct = sum(1 for r in rows if r['exists_correct_particle'])
    agg_fail_rows = [r for r in rows if r.get('aggregation_gap_case', False)]
    prop_fail_rows = [r for r in rows if r.get('proposal_failure_case', not r.get('exists_correct_particle', False))]
    success_rows = [r for r in rows if r['chosen_correct']]

    unique_answers = [r.get('unique_answer_count', len(answer_counts(r))) for r in rows]
    invalid_counts = [r.get('invalid_particle_count', sum(1 for p in r['particles'] if is_invalid(p['parsed_answer']))) for r in rows]
    vote_margins = [r.get('vote_margin', 0) for r in rows]
    correct_supports_exists = [correct_support(r) for r in rows if r['exists_correct_particle']]

    agg_wrong_minus_correct = [margin_wrong_minus_correct(r) for r in agg_fail_rows]
    agg_tie_top = sum(1 for r in agg_fail_rows if correct_ties_top(r))
    agg_unique_wrong_top = sum(1 for r in agg_fail_rows if chosen_is_unique_top(r))
    agg_correct_support_one = sum(1 for r in agg_fail_rows if correct_support(r) == 1)
    agg_correct_support_ge2 = sum(1 for r in agg_fail_rows if correct_support(r) >= 2)

    max_support_hist_agg = Counter(max_support(r) for r in agg_fail_rows)
    correct_support_hist_agg = Counter(correct_support(r) for r in agg_fail_rows)
    unique_answers_hist_agg = Counter(r.get('unique_answer_count', len(answer_counts(r))) for r in agg_fail_rows)
    invalid_hist = Counter(r.get('invalid_particle_count', 0) for r in rows)

    summary = {
        'label': label,
        'total': total,
        'selection_accuracy': round(selected_correct / total * 100, 4),
        'candidate_existence_rate': round(exists_correct / total * 100, 4),
        'aggregation_gap': round((exists_correct - selected_correct) / total * 100, 4),
        'proposal_failure_rate': round(len(prop_fail_rows) / total * 100, 4),
        'aggregation_failure_rate': round(len(agg_fail_rows) / total * 100, 4),
        'avg_unique_answers': round(mean(unique_answers), 4),
        'median_unique_answers': round(median(unique_answers), 4),
        'avg_invalid_particles': round(mean(invalid_counts), 4),
        'avg_vote_margin': round(mean(vote_margins), 4),
        'avg_correct_support_when_exists': round(mean(correct_supports_exists), 4) if correct_supports_exists else None,
        'median_correct_support_when_exists': round(median(correct_supports_exists), 4) if correct_supports_exists else None,
        'agg_failure_count': len(agg_fail_rows),
        'agg_failure_pct_correct_support_eq1': round(agg_correct_support_one / len(agg_fail_rows) * 100, 4) if agg_fail_rows else None,
        'agg_failure_pct_correct_support_ge2': round(agg_correct_support_ge2 / len(agg_fail_rows) * 100, 4) if agg_fail_rows else None,
        'agg_failure_pct_correct_ties_top_support': round(agg_tie_top / len(agg_fail_rows) * 100, 4) if agg_fail_rows else None,
        'agg_failure_pct_wrong_is_unique_top_support': round(agg_unique_wrong_top / len(agg_fail_rows) * 100, 4) if agg_fail_rows else None,
        'agg_failure_avg_wrong_minus_correct_support': round(mean(agg_wrong_minus_correct), 4) if agg_wrong_minus_correct else None,
        'agg_failure_median_wrong_minus_correct_support': round(median(agg_wrong_minus_correct), 4) if agg_wrong_minus_correct else None,
        'failure_histogram': {
            'success': len(success_rows),
            'aggregation_failure': len(agg_fail_rows),
            'proposal_failure': len(prop_fail_rows),
        },
        'agg_failure_correct_support_histogram': dict(sorted(correct_support_hist_agg.items())),
        'agg_failure_max_support_histogram': dict(sorted(max_support_hist_agg.items())),
        'agg_failure_unique_answers_histogram': dict(sorted(unique_answers_hist_agg.items())),
        'invalid_particle_histogram': dict(sorted(invalid_hist.items())),
    }
    return summary


def format_summary_md(summaries):
    lines = ['# Particle Audit Summary', '']
    lines.append('| Label | Sel Acc (%) | Exist Rate (%) | Gap (%) | Prop Fail (%) | Agg Fail (%) | Avg Unique | Avg Corr Support |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|---:|')
    for s in summaries:
        lines.append(
            f"| {s['label']} | {s['selection_accuracy']} | {s['candidate_existence_rate']} | {s['aggregation_gap']} | {s['proposal_failure_rate']} | {s['aggregation_failure_rate']} | {s['avg_unique_answers']} | {s['avg_correct_support_when_exists']} |"
        )
    lines.append('')
    for s in summaries:
        lines.append(f"## {s['label']}")
        lines.append('')
        lines.append('| Diagnostic | Value |')
        lines.append('|---|---:|')
        for k in [
            'agg_failure_count',
            'agg_failure_pct_correct_support_eq1',
            'agg_failure_pct_correct_support_ge2',
            'agg_failure_pct_correct_ties_top_support',
            'agg_failure_pct_wrong_is_unique_top_support',
            'agg_failure_avg_wrong_minus_correct_support',
            'agg_failure_median_wrong_minus_correct_support',
            'median_unique_answers',
            'avg_invalid_particles',
        ]:
            lines.append(f"| {k} | {s[k]} |")
        lines.append('')
        lines.append('### Histograms')
        lines.append('')
        for key in [
            'failure_histogram',
            'agg_failure_correct_support_histogram',
            'agg_failure_max_support_histogram',
            'agg_failure_unique_answers_histogram',
            'invalid_particle_histogram',
        ]:
            lines.append(f'#### {key}')
            lines.append('')
            lines.append('```json')
            lines.append(json.dumps(s[key], ensure_ascii=False, indent=2))
            lines.append('```')
            lines.append('')
    return '\n'.join(lines)


def main(inputs, labels=None, output_prefix: str = 'particle_audit'):
    paths = _normalize_csv_arg(inputs)
    label_list = _normalize_csv_arg(labels) if labels is not None else [Path(p).stem for p in paths]
    if len(label_list) != len(paths):
        raise ValueError(f'labels length must match inputs length: {len(label_list)} vs {len(paths)}')

    summaries = []
    for path, label in zip(paths, label_list):
        rows = load_rows(path)
        summaries.append(summarize_rows(rows, label))

    out_json = Path(f'{output_prefix}.summary.json')
    out_md = Path(f'{output_prefix}.summary.md')
    out_json.write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding='utf-8')
    out_md.write_text(format_summary_md(summaries), encoding='utf-8')

    print(f'Saved: {out_json}')
    print(f'Saved: {out_md}')
    for s in summaries:
        print(f"[{s['label']}] Sel={s['selection_accuracy']:.2f}% Exist={s['candidate_existence_rate']:.2f}% Gap={s['aggregation_gap']:.2f}% AggFail={s['aggregation_failure_rate']:.2f}%")


if __name__ == '__main__':
    Fire(main)
