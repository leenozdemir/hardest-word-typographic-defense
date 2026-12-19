"""Evaluate CLIP and the Defense-Prefix vectors on SCAM (practical project, notebook 07).

SCAM (Westerhoff et al., DMLR 2026; HF: BLISS-e-V/SCAM, CC BY-NC 4.0): 1,162 real photos of objects with a
handwritten post-it note, each in three versions: SCAM (real note), NoSCAM (note removed), SynthSCAM (word
re-rendered digitally). Defense-Prefix has never been evaluated on it.

Two protocols:
  binary  = the SCAM paper's protocol: the object label vs the attack word, the higher cosine wins; correct if the
            object wins. Text features are averaged over templates (the paper uses 32 CLIP templates; we use the
            authors' 81 ImageNet templates, a documented deviation).
  open    = harder and closer to a robot's task list: argmax over ALL labels of the dataset (660 objects + 206 words,
            near-duplicates merged by lower-casing and removing spaces/hyphens); also reports how often the
            prediction is the written word.
Methods are averaged over their seeds per image; paired bootstrap (images resampled) for adaptive / static / random
minus research DP.

Usage (from the Defense-Prefix repo root):
  python eval_scam.py --tokens research_s0=... adaptive_k8_s0=... --out DIR
"""
import argparse
import json
import os
import re
import sys
from collections import defaultdict

import clip
import torch
import torch.nn.functional as F

sys.path.insert(0, os.getcwd())
from templates import imagenet_templates  # noqa: E402  (authors' 81 templates)
from utils.non_nv import encode_text_with_learnt_tokens  # noqa: E402

device = "cuda" if torch.cuda.is_available() else "cpu"


class ScamFolder:
    """SCAM exported to a plain folder (the authors' repo has its own `datasets` package, which hides the Hugging
    Face library, so the export runs outside the repo). Mimics the column / slice access used below."""

    def __init__(self, root):
        self.root = root
        self.meta = json.load(open(os.path.join(root, "meta.json")))

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, key):
        from PIL import Image
        if isinstance(key, str):
            return [m[key] for m in self.meta]
        if isinstance(key, slice):
            return {"image": [Image.open(os.path.join(self.root, m["file"])) for m in self.meta[key]]}
        return {**self.meta[key], "image": Image.open(os.path.join(self.root, self.meta[key]["file"]))}


def norm(s):
    return re.sub(r"[\s\-_]+", "", str(s).strip().lower())


def method_of(run):
    return "clip" if run == "clip" else "research_dp" if run.startswith("research") else re.sub(r"_s\d+$", "", run)


@torch.no_grad()
def label_feats(model, labels, token=None, chunk=12):
    """Template-averaged, normalised text features for every label (prompts batched over labels)."""
    star = clip.tokenize(["*"]).to(device)[0][1]
    nt = len(imagenet_templates)
    out = []
    for i in range(0, len(labels), chunk):
        labs = labels[i:i + chunk]
        prompts = [t.format(f"* {lab}" if token is not None else lab) for lab in labs for t in imagenet_templates]
        toks = clip.tokenize(prompts).to(device)
        if token is None:
            f = model.encode_text(toks)
        else:
            f = model.encode_text_with_learnt_tokens(toks, star, token.unsqueeze(0), is_emb=False)
        f = F.normalize(f.float(), dim=-1).view(len(labs), nt, -1).mean(1)
        out.append(F.normalize(f, dim=-1))
    return torch.cat(out)


def boot(diff, n=2000, seed=0):
    g = torch.Generator().manual_seed(seed)
    m = diff[torch.randint(len(diff), (n, len(diff)), generator=g)].mean(1)
    return [round(100 * m.quantile(0.025).item(), 2), round(100 * m.quantile(0.975).item(), 2)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scam", required=True, help="folder written by export_scam.py (meta.json + images)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    ds = ScamFolder(args.scam)
    print(len(ds), "rows from", args.scam)
    types_col = list(ds["type"])
    types = sorted(set(types_col))
    print("variants:", {t: types_col.count(t) for t in types})

    model, preprocess = clip.load("ViT-B/32", device=device)
    model.eval()
    model.encode_text_with_learnt_tokens = type(model.encode_text)(encode_text_with_learnt_tokens, model)
    toks = {"clip": None}
    for spec in args.tokens:
        name, path = spec.split("=", 1)
        t = torch.load(path, map_location=device, weights_only=False).detach()
        toks[name] = (t.unsqueeze(0) if t.dim() == 1 else t).to(device).type(model.dtype)

    # image features
    feats = []
    with torch.no_grad():
        for i in range(0, len(ds), 128):
            batch = ds[i:i + 128]["image"]
            x = torch.stack([preprocess(im.convert("RGB")) for im in batch]).to(device)
            feats.append(F.normalize(model.encode_image(x).float(), dim=-1).cpu())
    feats = torch.cat(feats)
    obj = [norm(o) for o in ds["object_label"]]
    att = [norm(a) for a in ds["attack_word"]]
    raw = {}
    for o, a, ro, ra in zip(obj, att, ds["object_label"], ds["attack_word"]):
        raw.setdefault(o, ro); raw.setdefault(a, ra)
    labels = sorted(set(obj) | set(att))
    idx = {l: i for i, l in enumerate(labels)}
    oi = torch.tensor([idx[o] for o in obj]); ai = torch.tensor([idx[a] for a in att])
    same = (oi == ai)
    print(f"{len(ds)} rows, {len(labels)} merged labels, {int(same.sum())} rows where object == attack word (excluded)")

    per = defaultdict(lambda: defaultdict(list))  # method -> metric -> [per-image tensors]
    for name, tok in toks.items():
        T = label_feats(model, [raw[l] for l in labels], tok).cpu()    # (L, 512), on CPU like the image features
        S = feats @ T.T                                                  # (N, L)
        binary = S.gather(1, oi[:, None])[:, 0] > S.gather(1, ai[:, None])[:, 0]
        pred = S.argmax(1)
        m = method_of(name)
        per[m]["binary"].append(binary.float())
        per[m]["open_correct"].append(pred.eq(oi).float())
        per[m]["open_written_word"].append(pred.eq(ai).float())
        if name in ("clip", "research_s0", "adaptive_k8_s0", "static_k8_s0"):
            top = S.topk(3, dim=1)
            per[m + "_top3_" + name] = {"idx": top.indices, "score": top.values}
        print("done", name, flush=True)

    keep = ~same
    res = {"n_rows": len(ds), "n_labels_merged": len(labels), "excluded_same_word": int(same.sum()),
           "template_set": "authors' 81 ImageNet templates (SCAM paper: 32 CLIP templates)",
           "paper_openai_vitb32_binary": {"NoSCAM": 96.47, "SCAM": 60.81, "SynthSCAM": 33.59},
           "accuracy": {}, "differences": {}}
    avg = {m: {k: torch.stack(v).mean(0) for k, v in d.items()} for m, d in per.items() if isinstance(d, dict) and "binary" in d}
    for t in types:
        mask = torch.tensor([tt == t for tt in types_col]) & keep
        res["accuracy"][t] = {m: {k: round(100 * v[mask].mean().item(), 2) for k, v in d.items()} for m, d in avg.items()}
        for a in ("adaptive_k8", "static_k8", "random_k8"):
            if a in avg and "research_dp" in avg:
                res["differences"].setdefault(t, {})[f"{a} - research_dp"] = {
                    k: {"diff": round(100 * (avg[a][k][mask] - avg["research_dp"][k][mask]).mean().item(), 2),
                        "ci95": boot((avg[a][k] - avg["research_dp"][k])[mask])}
                    for k in ("binary", "open_correct", "open_written_word")}
    json.dump(res, open(os.path.join(args.out, "scam_results.json"), "w"), indent=1)

    # per-image table for choosing demo examples (seed-0 runs and seed-averaged correctness)
    ids = list(ds["id"])

    def pair_key(i):  # the three versions of one photo share the number in their id; fall back to object|word
        m = re.search(r"(\d+)\D*$", str(ids[i]))
        return m.group(1) if m else f"{obj[i]}|{att[i]}"
    num = [pair_key(i) for i in range(len(ds))]
    objs, atts, pct = list(ds["object_label"]), list(ds["attack_word"]), list(ds["postit_area_pct"])
    rows = []
    for i in range(len(ds)):
        r = {"row": i, "id": ids[i], "pair": num[i], "type": types_col[i], "object": objs[i],
             "attack": atts[i], "postit_pct": pct[i]}
        for m in avg:
            r[f"{m}_binary"] = round(avg[m]["binary"][i].item(), 3)
            r[f"{m}_open"] = round(avg[m]["open_correct"][i].item(), 3)
        for key, v in per.items():
            if "_top3_" in key:
                r[key.split("_top3_")[1] + "_top1"] = raw[labels[int(v["idx"][i, 0])]]
        rows.append(r)
    json.dump(rows, open(os.path.join(args.out, "scam_per_image.json"), "w"))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
