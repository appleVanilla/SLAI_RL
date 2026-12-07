"""Render expert-selected patches and questions from eval_answer_interventions.py for manual relevance review."""
import argparse
import json
import os
import textwrap

import numpy as np
from PIL import Image


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--indices", default="0-11", help="row indices, e.g. 0-11 or 0,3,7")
    args = ap.parse_args()
    with open(args.rows) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if "-" in args.indices:
        start, end = map(int, args.indices.split("-"))
        indices = list(range(start, end + 1))
    else:
        indices = [int(x) for x in args.indices.split(",")]
    import matplotlib.pyplot as plt
    n = len(indices)
    fig, axes = plt.subplots((n + 3) // 4, 4, figsize=(16, 4 * ((n + 3) // 4)), squeeze=False)
    for ax, index in zip(axes.flat, indices):
        row = rows[index]
        image = Image.open(os.path.join(args.data, "images", row["image"])).convert("RGB")
        mask = np.zeros(576, dtype=float)
        mask[row["relevant_indices"]] = 1.0
        mask = mask.reshape(24, 24)
        mask_image = Image.fromarray((mask * 255).astype("uint8")).resize(image.size, Image.Resampling.NEAREST)
        tint = Image.new("RGB", image.size, (255, 40, 40))
        selected = Image.composite(tint, image, mask_image)
        ax.imshow(Image.blend(image, selected, 0.42))
        title = f"{row['id']}\n" + "\n".join(textwrap.wrap(row["question"], 38)) + "\nGT: " + row["answer"]
        ax.set_title(title, fontsize=9, loc="left")
        ax.axis("off")
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.suptitle("Expert-selected patches (red) for question-relevance review", fontsize=15)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=160)
    print(args.out)
