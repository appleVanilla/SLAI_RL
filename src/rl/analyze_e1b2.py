"""Crossing persistence for E1b2 (theory_e1b2.json): first-up crossing of pi_1 = 1/2 along the posterior axis at S = 3k
steps (curve0) vs 4S = 12k steps (curve). Also re-derives the lambda-insensitivity summary at both checkpoints, so the
paper's E1b statements can be checked for robustness to the stopping time.
Usage: python analyze_e1b2.py <json> [out.json]"""
import sys, json, collections
import numpy as np

rows = json.load(open(sys.argv[1]))


def first_up_curve(p, x):
    """same convention as figures/make_fig1.py: 0 if pi > 1/2 at the lowest posterior, else the first upward
    crossing along the posterior axis, else 1."""
    p, x = np.asarray(p), np.asarray(x)
    if p[0] > 0.5:
        return 0.0
    for i in range(1, len(x)):
        if p[i] > 0.5 >= p[i - 1]:
            return float(x[i - 1] + (x[i] - x[i - 1]) * (0.5 - p[i - 1]) / (p[i] - p[i - 1] + 1e-12))
    return 1.0


def setting(r):
    return (r['G'], r['corr'], r['others'], r['nu'], r['z0'])


out = {}
for est in ['grpo', 'exact']:
    R = [r for r in rows if r['est'] == est]
    d, same_n, missing = [], 0, 0
    for r in R:
        a, b = first_up_curve(r['curve0'], r['eta1']), first_up_curve(r['curve'], r['eta1'])
        same_n += len(r['crossings0']) == len(r['crossings'])
        if a is None or b is None:
            missing += (a is None) != (b is None)
            continue
        d.append(abs(a - b))
    d = np.array(d)
    out[est] = {'runs': len(R), 'same_n_crossings': same_n, 'first_up_appears_or_vanishes': missing,
                'abs_shift_median': round(float(np.median(d)), 4), 'abs_shift_p90': round(float(np.percentile(d, 90)), 4),
                'abs_shift_max': round(float(d.max()), 4), 'shift_le_0.02': int((d <= 0.02).sum()), 'n_shift': len(d)}
    for key, ck, tag in [('crossings0', 'curve0', '3k'), ('crossings', 'curve', '12k')]:
        S = {}
        for r in R:
            S.setdefault(setting(r), []).append(first_up_curve(r[ck], r['eta1']))
        rng = []
        for k, v in S.items():
            rng.append(max(v) - min(v))
        rng = np.array(rng)
        out[est][f'lam_range_{tag}'] = {'settings': len(rng), 'le_0.05': int((rng <= 0.05 + 1e-9).sum()), 'le_0.06': int((rng <= 0.06).sum()),
                                        'median': round(float(np.median(rng)), 3), 'max': round(float(rng.max()), 3)}
    sh = collections.Counter()
    for r in R:
        big = abs(first_up_curve(r['curve0'], r['eta1']) - first_up_curve(r['curve'], r['eta1'])) > 0.02
        sh[f"others={r['others']},{r['corr']}"] += int(big)
    out[est]['shift_gt_0.02_by_setting'] = dict(sh)
    P = [r for r in R if r['G'] == 8 and r['corr'] == 'indep' and r['others'] == 0.05 and r['z0'] == -2.0]
    out[est]['fig2a_panel_max_shift'] = round(max(abs(first_up_curve(r['curve0'], r['eta1']) - first_up_curve(r['curve'], r['eta1'])) for r in P), 4)
print(json.dumps(out, indent=1))
if len(sys.argv) > 2:
    json.dump(out, open(sys.argv[2], 'w'), indent=1)
