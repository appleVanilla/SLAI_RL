"""Report reward for RL: text similarity + study-level operating-point clinical reward (CheXbert, in-process).

CheXbert labeler re-implemented from f1chexbert 0.0.2 (bert-base-uncased + 13 four-way heads + 1 two-way head,
weights models/report_metrics/chexbert/chexbert.pth), 'rrg' mapping: positive or uncertain -> 1, negative/blank -> 0.

Clinical reward for a study with reference-positive label set P (14 labels incl. No Finding) and generated labels m:
    sens  = |m ∩ P| / |P|                 (or 1 if P is empty and m is empty)
    alarm = 1[ m \\ P is not empty ]        (any asserted finding absent from the reference, incl. a wrong No Finding)
    r_clin = sens - lam * alarm
A constant normal template therefore earns 1 on normal studies but sens = 0 and alarm = 1 on abnormal ones.
Text reward: ROUGE-L F (beta=1.2, as pycocoevalcap) on R2Gen-normalised text.
"""
import os, re
from collections import OrderedDict
import torch
import torch.nn as nn

AFS = '/mnt/afs/260010240/medhallu'
LABELS = ["Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity", "Lung Lesion", "Edema", "Consolidation",
          "Pneumonia", "Atelectasis", "Pneumothorax", "Pleural Effusion", "Pleural Other", "Fracture",
          "Support Devices", "No Finding"]


class CheXbert(nn.Module):
    def __init__(self, device='cuda'):
        super().__init__()
        from transformers import BertConfig, BertModel, BertTokenizer
        snap = f'{AFS}/models/hf_cache/hub/models--bert-base-uncased/snapshots'
        sd = os.path.join(snap, sorted(os.listdir(snap))[0])
        self.tok = BertTokenizer.from_pretrained(sd)
        self.bert = BertModel(BertConfig())  # bert-base-uncased architecture
        h = self.bert.config.hidden_size
        self.linear_heads = nn.ModuleList([nn.Linear(h, 4) for _ in range(13)] + [nn.Linear(h, 2)])
        st = torch.load(f'{AFS}/models/report_metrics/chexbert/chexbert.pth', map_location='cpu')['model_state_dict']
        st = OrderedDict((k.replace('module.', ''), v) for k, v in st.items())
        missing, unexpected = self.load_state_dict(st, strict=False)
        assert not [m for m in missing if 'position_ids' not in m], missing
        self.dev = torch.device(device)
        self.to(self.dev).eval().requires_grad_(False)

    @torch.no_grad()
    def label(self, texts, bs=64):
        """returns list of sets of positive label names ('rrg' mode)."""
        out = []
        for s in range(0, len(texts), bs):
            ids = []
            for t in texts[s:s + bs]:
                t = re.sub(r'\s+', ' ', t.replace('\n', ' ')).strip()
                tk = self.tok.tokenize(t)
                x = self.tok.encode_plus(tk)['input_ids'] if tk else [self.tok.cls_token_id, self.tok.sep_token_id]
                if len(x) > 512:
                    x = x[:511] + [self.tok.sep_token_id]
                ids.append(x)
            L = max(len(x) for x in ids)
            inp = torch.zeros(len(ids), L, dtype=torch.long)
            att = torch.zeros(len(ids), L, dtype=torch.float)
            for i, x in enumerate(ids):
                inp[i, :len(x)] = torch.tensor(x)
                att[i, :len(x)] = 1
            hcls = self.bert(inp.to(self.dev), attention_mask=att.to(self.dev))[0][:, 0]
            cls = [hd(hcls).argmax(-1).tolist() for hd in self.linear_heads]
            for i in range(len(ids)):
                out.append({LABELS[j] for j in range(14) if cls[j][i] in (1, 3)})
        return out


def r2gen_clean(t):
    t = t.lower().replace('..', '.')
    sents = [re.sub(r"[.,?;*!%^&_+():\-\[\]{}]", '', s.replace('"', '').replace('/', '').replace('\\', '').replace("'", '')
                    .strip()) for s in re.split(r'\. ', t)]
    return ' . '.join(s for s in sents if s).split()


def rouge_l(hyp, ref, beta=1.2):
    h, r = r2gen_clean(hyp), r2gen_clean(ref)
    if not h or not r:
        return 0.0
    dp = [0] * (len(r) + 1)
    for x in h:
        prev = 0
        for j, y in enumerate(r, 1):
            cur = dp[j]
            dp[j] = prev + 1 if x == y else max(dp[j], dp[j - 1])
            prev = cur
    lcs = dp[-1]
    if lcs == 0:
        return 0.0
    p, rc = lcs / len(h), lcs / len(r)
    return (1 + beta ** 2) * p * rc / (rc + beta ** 2 * p)


NF = 'No Finding'


def clinical2(m, P, lam=0.5, mu=1.0):
    """v2 (hack-proof) operating-point reward. P_F / m_F = reference / generated findings (13 labels, No Finding removed).
    abnormal (P_F non-empty): sensitivity |m_F & P_F| / |P_F|;   strict normal (P == {NF}): +mu if the report asserts
    No Finding and no finding;   every asserted finding absent from the reference costs lam (per finding).
    Asserting No Finding on an abnormal study is only a miss (sens 0), so a report CheXbert cannot label (hedging)
    never beats the plain template; v1 penalised it as a false alarm, which RL exploited (T-spine osteophyte hack)."""
    P, m = set(P), set(m)
    PF, mF = P - {NF}, m - {NF}
    sens = len(mF & PF) / len(PF) if PF else 0.0
    spec = float(P == {NF} and NF in m and not mF)
    n_fp = len(mF - PF)
    return sens + mu * spec - lam * n_fp, sens, float(n_fp > 0)


def clinical(m, P, lam=0.5):
    P = set(P)
    sens = (len(m & P) / len(P)) if P else float(len(m) == 0)
    alarm = float(len(m - P) > 0)
    return sens - lam * alarm, sens, alarm


def clinical3(m, P, lam=0.0, nu=0.1):
    """v3 = per-sample Neyman-Pearson Lagrangian. abnormal study (>=1 reference finding): sensitivity - nu * #false
    findings (a fixed precision term); normal study (reference exactly {No Finding}): -lam * [any finding mentioned]
    (the false-alarm constraint, lam = dual variable); unlabelled reference: -nu * #findings.
    returns (reward, sensitivity, alarm-indicator)."""
    P, m = set(P), set(m); PF, mF = P - {NF}, m - {NF}
    n_fp = len(mF - PF)
    if PF:
        sens = len(mF & PF) / len(PF)
        return sens - nu * n_fp, sens, float(n_fp > 0)
    if P == {NF}:
        return -lam * float(n_fp > 0), 0.0, float(n_fp > 0)
    return -nu * n_fp, 0.0, float(n_fp > 0)


def clinical4(m, P, lam=0.0, nu=0.1):
    """v4 = v3 plus the per-finding precision term on normal studies too (as the label-space arbiter):
    abnormal: sens - nu * #FP;  normal: -lam * [alarm] - nu * #FP;  unlabelled: -nu * #FP."""
    P, m = set(P), set(m); PF, mF = P - {NF}, m - {NF}
    n_fp = len(mF - PF)
    if PF:
        sens = len(mF & PF) / len(PF)
        return sens - nu * n_fp, sens, float(n_fp > 0)
    if P == {NF}:
        return -lam * float(n_fp > 0) - nu * n_fp, 0.0, float(n_fp > 0)
    return -nu * n_fp, 0.0, float(n_fp > 0)


class ReportReward:
    def __init__(self, gamma=1.0, lam=0.5, device='cuda', version=2, mu=1.0, nu=0.1, rouge_w=1.0, exp_w=0.0, exp_tau=0.6):
        self.cx = CheXbert(device)
        self.gamma, self.lam, self.version, self.mu, self.nu, self.rouge_w = gamma, lam, version, mu, nu, rouge_w
        self.exp_w, self.exp_tau = exp_w, exp_tau

    def __call__(self, texts, refs, ref_pos, exp_p=None):
        """texts: list of generated reports; refs: reference texts; ref_pos: list of reference positive-label lists."""
        labs = self.cx.label(texts)
        out = []
        for t, r, P, m in zip(texts, refs, ref_pos, labs):
            ex = exp_p[len(out)] if exp_p is not None else None
            cl, s, al, rx = self.decision_reward(m, P, ex)
            rg = rouge_l(t, r)
            out.append({'r': self.rouge_w * rg + cl, 'rouge': rg, 'sens': s, 'alarm': al, 'rexp': rx, 'labs': set(m)})
        return out

    def decision_reward(self, m, P, ex=None):
        """label-set part of the reward (clinical + expert terms) as a function of the generated label set m, so that
        counterfactual credit can re-evaluate it with one finding toggled. returns (gamma*c + exp_w*rx, sens, alarm, rx)."""
        if self.version == 4:
            c, s, al = clinical4(m, P, self.lam, self.nu)
        elif self.version == 3:
            c, s, al = clinical3(m, P, self.lam, self.nu)
        elif self.version == 2:
            c, s, al = clinical2(m, P, self.lam, self.mu)
        else:
            c, s, al = clinical(m, P, self.lam)
        # expert (second-reader) decision reward: each mentioned finding earns p_expert(finding | image) - tau
        rx = sum(ex[f] - self.exp_tau for f in set(m) - {NF} if f in ex) if ex is not None else 0.0
        return self.gamma * c + self.exp_w * rx, s, al, rx


def op_metrics(labs, refs):
    """operating-point metrics (percent). abnormal = reference has >=1 of the 13 findings; normal = reference is
    exactly {No Finding}; studies whose reference has no CheXbert label are excluded from both."""
    ab = [(m, P) for m, P in zip(labs, refs) if set(P) - {NF}]
    no = [(m, P) for m, P in zip(labs, refs) if set(P) == {NF}]
    pct = lambda x: 100.0 * sum(x) / max(1, len(x))
    return {'abn_sens': pct([len((m - {NF}) & (set(P) - {NF})) / len(set(P) - {NF}) for m, P in ab]),
            'abn_any_hit': pct([bool((m - {NF}) & (set(P) - {NF})) for m, P in ab]),
            'abn_all_negative': pct([not (m - {NF}) for m, P in ab]),
            'abn_false_finding': pct([bool((m - {NF}) - set(P)) for m, P in ab]),
            'normal_false_alarm': pct([bool(m - {NF}) for m, P in no]),
            'normal_nf_recall': pct([NF in m and not (m - {NF}) for m, P in no]),
            'hedge_rate': pct([not m for m, P in zip(labs, refs)]), 'n_abn': len(ab), 'n_norm': len(no)}


if __name__ == '__main__':  # self-test against stored reference labels
    import json, sys, random
    items = json.load(open(f'{AFS}/data_proc/iuxray-report/test.json'))
    random.Random(0).shuffle(items)
    items = items[:int(sys.argv[1]) if len(sys.argv) > 1 else 200]
    dev = os.environ.get('DEV', 'cuda')
    cx = CheXbert(dev)
    labs = cx.label([x['answer'] for x in items])
    agree = sum(set(x['chexbert_positive']) == l for x, l in zip(items, labs)) / len(items)
    print('exact label-set agreement with stored chexbert_positive:', round(agree, 4))
    tmpl = 'The heart is normal in size. The lungs are clear. No pleural effusion or pneumothorax.'
    rr = ReportReward(device=dev)
    sc = rr([tmpl] * len(items), [x['answer'] for x in items], [x['chexbert_positive'] for x in items])
    ab = [s for s, x in zip(sc, items) if x['chexbert_positive'] != ['No Finding']]
    no = [s for s, x in zip(sc, items) if x['chexbert_positive'] == ['No Finding']]
    print('template: abnormal mean r %.3f sens %.3f | normal mean r %.3f' % (
        sum(s['r'] for s in ab) / max(1, len(ab)), sum(s['sens'] for s in ab) / max(1, len(ab)),
        sum(s['r'] for s in no) / max(1, len(no))))
