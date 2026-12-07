"""Certified NP optimum for theory_enum's E2 population (known posteriors), to score the estimators' dual-ascent solutions
(Codex round 5: the Lagrangian bisection is not a certificate when the budget binds between deterministic policies).
Per state s and action type t (2^F types): value v_st = a_t . E[Y/|Y|; abnormal | s] - nu * a_t . (1 - eta_s) (the J of
theory_enum.evaluate, averaged over states); alarm cost c_st = P(normal | s) * 1[t != 0] / sum_s P(normal | s).
  MILP (deterministic policies, the class the estimators are evaluated in: pi > 1/2): binary x_st, sum_t x_st = 1,
      sum_st c_st x_st <= alpha, maximise mean_s sum_t v_st x_st.
  LP (randomised policies): the same with 0 <= x_st <= 1 (upper bound on J for any policy).
Reports per (nu, alpha): both optima and each estimator's FA, J, feasibility (FA <= alpha exactly, and <= alpha + 0.5
points) and its objective gap J*_MILP - J. Usage: python theory_oracle.py E2.json [E2b.json ...]
"""
import sys, json
import numpy as np
from scipy.optimize import milp, linprog, LinearConstraint, Bounds
import theory_enum as T


def certified(pb, PY, nu, alpha, integer=True):
    S, Tn = PY.shape[0], pb.T
    eta = PY @ pb.Ys  # [S, F]
    npos = pb.Ys.sum(1)
    tp = PY[:, 1:] @ (pb.Ys[1:] / npos[1:, None])  # [S, F]
    v = (tp - nu * (1 - eta)) @ pb.At.T  # [S, T]
    pn = PY[:, 0]
    c = (pn[:, None] * (pb.At.sum(1)[None] > 0)) / pn.sum()  # [S, T]
    nvar = S * Tn
    A_eq = np.zeros((S, nvar))
    for s in range(S):
        A_eq[s, s * Tn:(s + 1) * Tn] = 1
    cons = [LinearConstraint(A_eq, 1, 1), LinearConstraint(c.reshape(1, -1), -np.inf, alpha)]
    obj = -v.reshape(-1) / S
    if integer:
        r = milp(obj, constraints=cons, integrality=np.ones(nvar), bounds=Bounds(0, 1), options={'time_limit': 600})
    else:
        r = linprog(obj, A_ub=c.reshape(1, -1), b_ub=[alpha], A_eq=A_eq, b_eq=np.ones(S), bounds=(0, 1), method='highs')
    x = r.x.reshape(S, Tn)
    J = float(-r.fun)
    fa = float((c * x).sum())
    out = {'J': round(J, 5), 'FA': round(100 * fa, 2), 'status': str(r.status)}
    if integer:
        dec = pb.At[x.argmax(1)]
        out.update({k: v_ for k, v_ in T.evaluate(pb, np.where(dec > 0, 0.99, 0.01), PY, nu).items() if k in ('sens', 'FP_per_study')})
    return out


if __name__ == '__main__':
    pb = T.Problem(3, 8)
    PY, _ = T.population(3, 300, 0)
    rows = []
    for fn in sys.argv[1:]:
        d = json.load(open(fn))
        rows += d['e2'] if isinstance(d, dict) else d
    out = []
    for r in rows:
        om, ol = certified(pb, PY, r['nu'], r['alpha'], True), certified(pb, PY, r['nu'], r['alpha'], False)
        line = {'nu': r['nu'], 'alpha': r['alpha'], 'oracle': om, 'oracle_lp': ol}
        for est in ['grpo', 'cgrpo', 'exact']:
            e = r[est]
            line[est] = {'sens': e['sens'], 'FA': e['FA'], 'J': e['J'], 'lam': e['lam'],
                         'feasible': e['FA'] <= 100 * r['alpha'] + 1e-9, 'feasible_tol0.5': e['FA'] <= 100 * r['alpha'] + 0.5,
                         'gap': round(om['J'] - e['J'], 5)}
        out.append(line)
        print(json.dumps(line), flush=True)
    json.dump(out, open('E:/hku/medhallu/runs_local/theory_oracle_e2.json', 'w'), indent=1)
