"""Lexical (NegEx-style) finding labeller, independent of CheXbert.
A sentence is positive for finding f when f's anatomy/finding keyword (cad_rule.KEY) occurs and is not negated:
 - a negation cue within the 10 words before the keyword, in the same clause (no, without, negative for, free of, ...,
   normal, unremarkable), or
 - a normality cue within the 8 words after it, in the same clause (is normal, unremarkable, within normal limits,
   clear, intact, not enlarged, ...).
Uncertain mentions (possible, may represent) count as positive. Used (1) as a CheXbert-free sentence labeller in the
realiser and in the reranking baseline, and (2) as a second evaluation labeller (boot.py --labeller lex).
"""
import re
from cad_rule import KEY

F13 = list(KEY)
KRE = {f: re.compile(KEY[f]) for f in F13}
_PRE = re.compile(r"\b(no|not|without|negative for|free of|clear of|absence of|absent|resolved|resolution of|"
                  r"rule out|ruled out|removed|nor|normal|unremarkable|negative)\b")
_POST = re.compile(r"\b(normal|unremarkable|within normal limits|clear|intact|negative|not (?:seen|identified|present|"
                   r"enlarged|evident|visualized)|absent|resolved|has resolved|have resolved|top normal)\b")
_CLAUSE = re.compile(r"[;:]| but | however | although | with the exception of | except | and (?:the|there) | there (?:is|are) ")  # NegEx-style scope terminators (list commas do not end a negation scope)


def _negated(s, m):
    pre = _CLAUSE.split(s[:m.start()])[-1]
    post = _CLAUSE.split(s[m.end():])[0]
    if _PRE.search(' '.join(pre.split()[-10:])):
        return True
    return bool(_POST.search(' '.join(post.split()[:8])))


def sent_labels(s):
    s = s.lower()
    out = set()
    for f in F13:
        for m in KRE[f].finditer(s):
            if not _negated(s, m):
                out.add(f); break
    return frozenset(out)


def sents(t):
    return [x.strip() for x in re.split(r'(?<=\.)\s+', t) if x.strip()]


def report_labels(t):
    out = set()
    for s in sents(t):
        out |= sent_labels(s)
    return frozenset(out)
