"""Convert public VQA datasets to MedAlign/LLaVA JSON format.
Output per dataset: {out}/{name}/images/*, train.json, test.json with fields
  id, image, conversations=[{from:human,value:"<image>\nQ"},{from:gpt,value:A}], answer_type (OPEN/CLOSED), question, answer
"""
import os, sys, json, glob, io, zipfile, argparse
import pandas as pd

AFS = "/mnt/afs/260010240/medhallu"


def rec(i, img, q, a, at):
    return {"id": i, "image": img, "question": q, "answer": a, "answer_type": at,
            "conversations": [{"from": "human", "value": "<image>\n" + q}, {"from": "gpt", "value": a}]}


def hf_parquet(src, dst, name):
    os.makedirs(f"{dst}/images", exist_ok=True)
    out = {}
    for split in ["train", "test"]:
        files = sorted(glob.glob(f"{src}/**/{split}-*.parquet", recursive=True))
        df = pd.concat([pd.read_parquet(f) for f in files])
        recs = []
        for k, row in enumerate(df.itertuples()):
            img = row.image
            name = f"{split}_{k:05d}.jpg"
            p = f"{dst}/images/{name}"
            if not os.path.exists(p):
                with open(p, "wb") as f:
                    f.write(img["bytes"])
            a = str(row.answer).strip()
            at = "CLOSED" if a.lower() in ("yes", "no") else "OPEN"
            recs.append(rec(f"{name}_{split}_{k}", name, str(row.question).strip(), a, at))
        out[split] = recs
    return out


def slake(src, dst):
    os.makedirs(f"{dst}/images", exist_ok=True)
    zips = glob.glob(f"{src}/**/imgs.zip", recursive=True)
    if zips and not os.path.exists(f"{dst}/images/.unzipped"):
        with zipfile.ZipFile(zips[0]) as z:
            z.extractall(f"{dst}/images_raw")
        open(f"{dst}/images/.unzipped", "w").close()
    root = f"{dst}/images_raw/imgs" if os.path.isdir(f"{dst}/images_raw/imgs") else f"{dst}/images_raw"
    out = {}
    for split, fn in [("train", "train.json"), ("test", "test.json")]:
        cand = glob.glob(f"{src}/**/{fn}", recursive=True)
        data = json.load(open(cand[0]))
        recs = []
        for d in data:
            if d.get("q_lang", "en") != "en":
                continue
            img = os.path.relpath(os.path.join(root, d["img_name"]), f"{dst}/images")
            recs.append(rec(f"slake_{split}_{d['qid']}", img, d["question"].strip(), str(d["answer"]).strip(),
                            d["answer_type"].upper()))
        out[split] = recs
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="vqa-rad,SLAKE")
    a = ap.parse_args()
    for name in a.datasets.split(","):
        src, dst = f"{AFS}/data/{name}", f"{AFS}/data_proc/{name}"
        os.makedirs(dst, exist_ok=True)
        out = slake(src, dst) if name == "SLAKE" else hf_parquet(src, dst, name)
        for split, recs in out.items():
            json.dump(recs, open(f"{dst}/{split}.json", "w"))
            n_open = sum(r["answer_type"] == "OPEN" for r in recs)
            print(name, split, len(recs), "open", n_open, "closed", len(recs) - n_open)
