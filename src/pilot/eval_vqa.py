"""Evaluate a (LoRA-)tuned Med-LVLM (LLaVA-Med or Qwen2.5-VL backend) on a VQA split with MedAlign's metric.
Modes: image (default), blind (no image), gray (uninformative gray image)."""
import os, json, argparse, time
import torch
from common import vqa_score, load_json, seed_all, AFS


def evaluate(be, model, items, image_folder, mode="image", num_beams=1, bs=32, max_new_tokens=32):
    preds = []
    for s in range(0, len(items), bs):
        chunk = items[s:s + bs]
        its = [be.make(it, image_folder, mode) for it in chunk]
        _, texts = be.generate(model, its, max_new_tokens=max_new_tokens, do_sample=False, num_beams=num_beams)
        preds += [{"question_id": it["id"], "text": t} for it, t in zip(chunk, texts)]
    return preds


def summarize(items, preds):
    o_rec, o_f1, c_hit, lens, per = [], [], [], [], []
    for it, p in zip(items, preds):
        s = vqa_score(p["text"], it["answer"], it["answer_type"])
        lens.append(len(p["text"].split()))
        if it["answer_type"] == "OPEN":
            o_rec.append(s["recall"]); o_f1.append(s["f1"]); per.append(s["recall"])
        else:
            c_hit.append(s["closed_hit"]); per.append(s["closed_hit"])
    m = lambda x: 100.0 * sum(x) / max(1, len(x))
    return {"open_recall": m(o_rec), "open_f1": m(o_f1), "closed_acc": m(c_hit), "n_open": len(o_rec),
            "n_closed": len(c_hit), "mean_len_words": sum(lens) / max(1, len(lens))}, per


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="llava", choices=["llava", "qwen", "huatuo"])
    ap.add_argument("--model_path", default=None)
    ap.add_argument("--no_suffix", action="store_true")
    ap.add_argument("--dataset", default="vqa-rad")
    ap.add_argument("--split", default="test")
    ap.add_argument("--adapter", default=None, help="LoRA adapter(s), comma-separated, merged in order")
    ap.add_argument("--out", required=True)
    ap.add_argument("--beams", type=int, default=1)
    ap.add_argument("--modes", default="image")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    seed_all(0)
    from backend import get_backend
    be = get_backend(a.backend, a.model_path, suffix=not a.no_suffix)
    model = be.model
    if a.adapter:
        from peft import PeftModel
        for ad in a.adapter.split(","):
            model = PeftModel.from_pretrained(model, ad).merge_and_unload()
            sw = os.path.join(ad, "steer_W.safetensors")
            if os.path.exists(sw):  # MedAlign-style steering matrix is part of the model at inference
                from safetensors.torch import load_file
                from align import LlavaAligner
                st = load_file(sw)
                al = LlavaAligner(model, layer=int(st["layer"]), steer=True, with_expert=False)
                al.W.data.copy_(st["W"].cuda())
                al.install_callback()
                print("loaded steering W at layer", int(st["layer"]), flush=True)
    model.eval()
    d = f"{AFS}/data_proc/{a.dataset}"
    items = load_json(f"{d}/{a.split}.json")
    if a.limit:
        items = items[:a.limit]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    allm = {}
    for mode in a.modes.split(","):
        t0 = time.time()
        preds = evaluate(be, model, items, f"{d}/images", mode=mode, num_beams=a.beams)
        met, _ = summarize(items, preds)
        met.update({"secs": time.time() - t0})
        allm[mode] = met
        with open(f"{a.out}.{mode}.preds.jsonl", "w") as f:
            for p in preds:
                f.write(json.dumps(p) + "\n")
        print(mode, json.dumps(met), flush=True)
    allm.update({"dataset": a.dataset, "backend": a.backend, "adapter": a.adapter, "beams": a.beams})
    json.dump(allm, open(a.out + ".metrics.json", "w"), indent=1)
