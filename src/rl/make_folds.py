"""Image-disjoint K-fold splits of a training set (for cross-fitted RL).
python make_folds.py <dataset> [K=2]  ->  data_proc/<D>/folds/f{i}of{K}.json (fold i) and minus_f{i}of{K}.json (all but i)
Images are assigned to folds by a stable hash of the image path, so all questions about an image stay together."""
import sys, os, json, hashlib, collections
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'pilot'))
AFS = '/mnt/afs/260010240/medhallu'
D = sys.argv[1]
K = int(sys.argv[2]) if len(sys.argv) > 2 else 2
if os.path.exists(f'{AFS}/data_proc/{D}/folds/minus_f0of{K}.json'):
    sys.exit(print('folds exist; not overwriting (runs depend on them)'))
items = json.load(open(f'{AFS}/data_proc/{D}/train.json'))
_ck = {}


def key(it):  # content hash: VQA-RAD / PathVQA store one file per question, so the same image has many file names
    if 'subject_id' in it:  # MIMIC-CXR: patient-disjoint folds, like the official patient-level train / test split
        return hashlib.md5(it['subject_id'].encode()).hexdigest()
    p = it['image']
    if p not in _ck:
        _ck[p] = hashlib.md5(open(f'{AFS}/data_proc/{D}/images/{p}', 'rb').read()).hexdigest()
    return _ck[p]


fold = lambda it: int(key(it), 16) % K
os.makedirs(f'{AFS}/data_proc/{D}/folds', exist_ok=True)
cnt = collections.Counter(fold(it) for it in items)
for i in range(K):
    fi = [it for it in items if fold(it) == i]
    mi = [it for it in items if fold(it) != i]
    json.dump(fi, open(f'{AFS}/data_proc/{D}/folds/f{i}of{K}.json', 'w'))
    json.dump(mi, open(f'{AFS}/data_proc/{D}/folds/minus_f{i}of{K}.json', 'w'))
    print(D, 'fold', i, 'items', len(fi), 'images', len(set(key(it) for it in fi)), 'complement', len(mi))
