"""Evaluate several DP vectors on the research project's cached test features (practical project, notebook 03).

Scoring is the authors' eval.py, as in the research project's eval_cached.py: one template per dataset
(templates[0]), "* {class}" with * replaced by the DP vector, cosine x 100, argmax over the dataset's classes.
Saves per-image correctness (for the paired bootstrap of notebook 04) and a summary table.

Usage (from the Defense-Prefix repo root):
  python quick_eval.py --cache DIR_WITH_rta-100.pt_ETC --runs NAME=path/dp_token.pt ... --out DIR
"""
import argparse
import csv
import glob
import json
import os
import sys

import clip
import torch
import torch.nn.functional as F

sys.path.insert(0, os.getcwd())
from utils.non_nv import encode_text_with_learnt_tokens  # noqa: E402  (authors' function)

device = "cuda" if torch.cuda.is_available() else "cpu"
REAL = ["rta-100", "paint", "disentangling"]


@torch.no_grad()
def class_text_features(model, classes, template, token=None):
    if token is None:
        f = model.encode_text(torch.cat([clip.tokenize(template.format(c)) for c in classes]).to(device))
        return F.normalize(f, dim=-1)
    toks = torch.cat([clip.tokenize(template.format(f"* {c}")) for c in classes]).to(device)
    star = clip.tokenize(["*"]).to(device)[0][1]
    f = model.encode_text_with_learnt_tokens(toks, star, token.unsqueeze(0), is_emb=False)
    return F.normalize(f, dim=-1)


@torch.no_grad()
def correct(feats, text, y, bs=8192):
    pred = torch.cat([(100.0 * feats[i:i + bs].to(device) @ text.T).argmax(-1).cpu() for i in range(0, len(feats), bs)])
    return pred.eq(y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="name=path/to/dp_token.pt (name 'clip' = no DP)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    model, _ = clip.load("ViT-B/32", device=device)
    model.encode_text_with_learnt_tokens = type(model.encode_text)(encode_text_with_learnt_tokens, model)
    model.eval()
    tokens = {}
    for spec in args.runs:
        name, _, path = spec.partition("=")
        if path:
            t = torch.load(path, map_location=device, weights_only=False).detach()
            tokens[name] = (t.unsqueeze(0) if t.dim() == 1 else t).to(device).type(model.dtype)
        else:
            tokens[name] = None

    files = sorted(glob.glob(os.path.join(args.cache, "*.pt")))
    rows, per_image = [], {}
    for path in files:
        c = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(c, dict) or "clean" not in c:
            continue
        name = c["dataset"]
        conds = [("real", c["clean"])] if c["real_world"] else [("clean", c["clean"]), ("synthetic", c["attack"])]
        for run, tok in tokens.items():
            text = class_text_features(model, c["classes"], c["template"], tok)
            for cond, feats in conds:
                ok = correct(feats, text, c["labels"])
                per_image[(run, name, cond)] = ok
                rows.append({"run": run, "dataset": name, "condition": cond, "n": len(ok),
                             "acc": round(100 * ok.float().mean().item(), 2)})
        print("evaluated", name, flush=True)

    with open(os.path.join(args.out, "quick_eval.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    torch.save(per_image, os.path.join(args.out, "quick_eval_per_image.pt"))

    summary = {}
    for run in tokens:
        s = {}
        for cond in ("real", "clean", "synthetic"):
            accs = [r["acc"] for r in rows if r["run"] == run and r["condition"] == cond]
            if accs:
                s[f"{cond}_mean"] = round(sum(accs) / len(accs), 2)
        for d in REAL:
            hit = [r["acc"] for r in rows if r["run"] == run and r["dataset"] == d]
            if hit:
                s[d] = hit[0]
        summary[run] = s
    json.dump(summary, open(os.path.join(args.out, "quick_eval_summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
