"""Answer-level relevant/control region interventions on one open question per image.
Measures reference-answer log-probability and greedy generated-answer changes; resumable JSONL."""
import argparse
import json
import os

import torch
from common import load_json, seed_all, vqa_score, AFS
from eval_metrics.evaluate_metrics import calculate_f1score
from eval_metrics.glossary import normalize_word


def text_metrics(pred, gt):
    p = normalize_word(pred.lower())
    g = normalize_word(gt.lower())
    _, precision, _ = calculate_f1score(p, g)
    s = vqa_score(pred, gt, "OPEN")
    return {"recall": s["recall"], "precision": precision, "em": s["em"]}


def mean_lp(model, be, items, answer):
    values = be.logprobs(model, items, [be.answer_ids(answer) for _ in items])
    return [float(x.float().mean()) for x in values]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="llava", choices=["llava", "huatuo"])
    ap.add_argument("--dataset", default="SLAKE")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--limit", type=int, default=50, help="number of unique images, one open question each")
    ap.add_argument("--region_frac", type=float, default=0.15)
    ap.add_argument("--max_new_tokens", type=int, default=32)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    seed_all(0)
    from backend import get_backend, Item
    from align import LlavaAligner, region_removed, control_removed

    be = get_backend(args.backend)
    model = be.model
    W = None
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
        sw = os.path.join(args.adapter, "steer_W.safetensors")
        if os.path.exists(sw):
            from safetensors.torch import load_file
            W = load_file(sw)
    model.eval()
    al = LlavaAligner(model, layer=int(W["layer"]) if W is not None else 20, steer=W is not None, with_expert=True)
    if W is not None:
        al.W.data.copy_(W["W"].cuda())
    al.install_callback()
    data = f"{AFS}/data_proc/{args.dataset}"
    records = load_json(f"{data}/test.json")
    seen_images = set()
    items = []
    for record in records:
        if record["answer"].strip().lower() in ("yes", "no") or record["image"] in seen_images:
            continue
        seen_images.add(record["image"])
        items.append(record)
        if len(items) >= args.limit:
            break
    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            done = {json.loads(line)["id"] for line in f if line.strip()}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for record in items:
            if record["id"] in done:
                continue
            item = be.make(record, f"{data}/images", "image")
            px = item.pix[None]
            _, attention = al.expert_targets(px)
            variants = [item.pix]
            for pixels in (region_removed(px.cuda(), attention, args.region_frac),
                           control_removed(px.cuda(), attention, args.region_frac, generator=generator)):
                variants.append(pixels[0].to(item.pix.dtype).cpu())
            model_items = [Item(item.ids, pixels) for pixels in variants]
            lps = mean_lp(model, be, model_items, record["answer"])
            _, texts = be.generate(model, model_items, max_new_tokens=args.max_new_tokens)
            names = ["clean", "relevant", "control"]
            k = max(1, int(args.region_frac * attention.shape[-1]))
            row = {"id": record["id"], "image": record["image"], "question": record["question"],
                   "answer": record["answer"], "expert_attention": attention[0].float().cpu().tolist(),
                   "relevant_indices": attention[0].topk(k).indices.cpu().tolist(), "variants": {}}
            for name, lp, text in zip(names, lps, texts):
                row["variants"][name] = {"logprob": lp, "text": text, **text_metrics(text, record["answer"])}
            row["logprob_drop_relevant"] = lps[0] - lps[1]
            row["logprob_drop_control"] = lps[0] - lps[2]
            with open(args.out, "a") as f:
                f.write(json.dumps(row) + "\n")
            print("ANSWER_INTERVENTION", record["id"], row["logprob_drop_relevant"], row["logprob_drop_control"], flush=True)
    rows = [json.loads(line) for line in open(args.out) if line.strip()]
    summary = {"n": len(rows), "backend": args.backend, "dataset": args.dataset, "adapter": args.adapter,
               "unique_images": len({r["image"] for r in rows}), "region_frac": args.region_frac}
    for name in ["clean", "relevant", "control"]:
        summary[name] = {k: sum(r["variants"][name][k] for r in rows) / len(rows)
                         for k in ["logprob", "recall", "precision", "em"]}
        summary[name]["changed_from_clean"] = sum(
            normalize_word(r["variants"][name]["text"].lower()) != normalize_word(r["variants"]["clean"]["text"].lower())
            for r in rows) / len(rows)
    for key in ["logprob_drop_relevant", "logprob_drop_control"]:
        summary[key] = sum(r[key] for r in rows) / len(rows)
    with open(args.out + ".summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
