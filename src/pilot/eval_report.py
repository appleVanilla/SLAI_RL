"""Generate radiology reports (IU-Xray / MIMIC-CXR findings) with a (LoRA-)tuned Med-LVLM and save predictions.
Scoring is done separately by report_metrics.py (BLEU, ROUGE-L, METEOR, BERTScore, CheXbert, RadGraph, RaTEScore) in
its own venv. Writes <out>.preds.jsonl ({"question_id", "text"}) and <out>.gen.json (decoding settings, timing)."""
import os, json, argparse, time
import torch
from common import load_json, seed_all, AFS


def load_model_with_adapter(be, adapter):
    model = be.model
    if adapter:
        from peft import PeftModel
        for ad in adapter.split(","):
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
    return model.eval()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="llava", choices=["llava", "huatuo"])
    ap.add_argument("--dataset", default="iuxray-report")
    ap.add_argument("--split", default="test")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--beams", type=int, default=1)
    ap.add_argument("--max_new_tokens", type=int, default=160)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    seed_all(0)
    from backend import get_backend
    be = get_backend(a.backend, suffix=False)  # no "single word or phrase" suffix for reports
    model = load_model_with_adapter(be, a.adapter)
    d = f"{AFS}/data_proc/{a.dataset}"
    items = load_json(f"{d}/{a.split}.json")
    if a.limit:
        items = items[:a.limit]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    pf = a.out + ".preds.jsonl"
    done = {}
    if os.path.exists(pf):  # resume
        for l in open(pf):
            p = json.loads(l); done[p["question_id"]] = p
    t0 = time.time()
    todo = [it for it in items if it["id"] not in done]
    with open(pf, "a") as f:
        for s in range(0, len(todo), a.bs):
            chunk = todo[s:s + a.bs]
            its = [be.make(it, f"{d}/images", "image") for it in chunk]
            _, texts = be.generate(model, its, max_new_tokens=a.max_new_tokens, do_sample=False, num_beams=a.beams,
                                   repetition_penalty=1.0)
            for it, t in zip(chunk, texts):
                f.write(json.dumps({"question_id": it["id"], "text": t}) + "\n")
            f.flush()
            print(f"{min(s + a.bs, len(todo))}/{len(todo)}", flush=True)
    lens = [len(json.loads(l)["text"].split()) for l in open(pf)]
    json.dump({"dataset": a.dataset, "adapter": a.adapter, "beams": a.beams, "max_new_tokens": a.max_new_tokens,
               "n": len(lens), "mean_words": sum(lens) / max(1, len(lens)), "secs": time.time() - t0},
              open(a.out + ".gen.json", "w"), indent=1)
    print("REPORTS DONE", a.out, flush=True)
