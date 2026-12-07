"""Debug batched generation for a backend: raw generated ids for bs=1 and bs=2 (left-padded), image and blind."""
import sys, json, torch
import common as C
from backend import get_backend

name = sys.argv[1] if len(sys.argv) > 1 else "huatuo"
attn = sys.argv[2] if len(sys.argv) > 2 else None
be = get_backend(name)
if attn:  # optionally switch attention implementation (e.g. eager) to test SDPA + left padding
    be.model.config._attn_implementation = attn
    for lay in be.model.get_model().layers:
        lay.self_attn.config._attn_implementation = attn
items = json.load(open(f"{C.AFS}/data_proc/SLAKE/test.json"))[:2]
d = f"{C.AFS}/data_proc/SLAKE/images"
for mode in ["image", "blind"]:
    its = [be.make(it, d, mode) for it in items]
    for bs in (1, 2):
        sub = its[:bs]
        seqs, texts = be.generate(be.model, sub, max_new_tokens=8, do_sample=False)
        print(mode, "bs", bs, [s.tolist() for s in seqs], texts, flush=True)
        # also the raw generate output without post-processing
        base = be.model
        prompts = [i.ids for i in sub]
        L = max(len(p) for p in prompts)
        pad = be.tok.pad_token_id
        ids = torch.full((bs, L), pad, dtype=torch.long); am = torch.zeros((bs, L), dtype=torch.long)
        for k, p in enumerate(prompts):
            ids[k, L - len(p):] = p; am[k, L - len(p):] = 1
        base.config.tokenizer_padding_side = "left"
        imgs = None if sub[0].pix is None else torch.stack([i.pix for i in sub]).to("cuda", torch.bfloat16)
        with torch.no_grad():
            out = base.generate(inputs=ids.cuda(), attention_mask=am.cuda(), images=imgs, max_new_tokens=8,
                                do_sample=False, use_cache=True, pad_token_id=pad, eos_token_id=be.tok.eos_token_id,
                                output_scores=True, return_dict_in_generate=True)
        base.config.tokenizer_padding_side = "right"
        sc = out.scores[0].float()
        print("   raw", out.sequences.tolist(), "first-step nan:", bool(torch.isnan(sc).any()),
              "top:", sc.topk(3, -1).indices.tolist(), flush=True)
