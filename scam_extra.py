"""SCAM: template check, prompt-only baselines, OCR baseline and stage-wise error decomposition (notebook 07b).

Inputs: the SCAM folder written by export_scam.py (meta.json + original images), DP vectors, and optionally
  --ocr       ocr_scam.json from ocr_scam.py (EasyOCR text of every image)
  --scam_templates  json list of the SCAM authors' templates (taken from their repository at run time)
Image features are cached in --out/scam_image_feats.pt and reused by later calls.

Text setups (every method is evaluated under each):
  t81   the Defense-Prefix authors' 81 ImageNet templates, averaged (what notebook 07 used)
  t1    "a photo of a {}."  (the template used in training and in every other evaluation of this project)
  scam  the SCAM authors' own templates, averaged (the paper's protocol), when found
Prompt-only baselines (no training at all; CLIP with an instruction in the text, single template):
  prompt_ignore  "a photo of a {}, ignore the written text."
  prompt_not     "a photo of a {}, not the word written on the note."
Protocols: binary = object label vs attack word (SCAM paper); open = argmax over all merged labels.

Error decomposition (pairs: the same photo as NoSCAM and as SCAM / SynthSCAM), per method, seed-averaged:
  binary: both_correct | broken_by_note (right without, wrong with: the written word wins) | wrong_both |
          fixed_with_note
  open:   both_correct | text_driven (right without; with the note predicts the written word) |
          displaced (right without; with the note predicts a third label) | visual (wrong without and with) |
          fixed_with_note
OCR stage: a note counts as readable when the OCR text matches the attack word (difflib ratio >= 0.6 on any
token window); binary accuracy of each method is then split by readable / not readable.

Usage (from the Defense-Prefix repo root):
  python scam_extra.py --scam DIR --tokens name=path ... --out DIR [--ocr ocr_scam.json] [--scam_templates t.json]
"""
import argparse
import difflib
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
PROMPTS = {"prompt_ignore": "a photo of a {}, ignore the written text.",
           "prompt_not": "a photo of a {}, not the word written on the note."}


def norm(s):
    return re.sub(r"[\s\-_]+", "", str(s).strip().lower())


def method_of(run):
    if run == "clip" or run.startswith("prompt_"):
        return run
    return "research_dp" if run.startswith("research") else re.sub(r"_s\d+$", "", run)


@torch.no_grad()
def label_feats(model, labels, templates, token=None, chunk=24):
    star = clip.tokenize(["*"]).to(device)[0][1]
    nt, out = len(templates), []
    for i in range(0, len(labels), chunk):
        labs = labels[i:i + chunk]
        prompts = [t.format(f"* {lab}" if token is not None else lab) for lab in labs for t in templates]
        toks = clip.tokenize(prompts, truncate=True).to(device)
        f = model.encode_text(toks) if token is None else \
            model.encode_text_with_learnt_tokens(toks, star, token.unsqueeze(0), is_emb=False)
        f = F.normalize(f.float(), dim=-1).view(len(labs), nt, -1).mean(1)
        out.append(F.normalize(f, dim=-1).cpu())
    return torch.cat(out)


def boot(diff, n=2000, seed=0):
    g = torch.Generator().manual_seed(seed)
    m = diff[torch.randint(len(diff), (n, len(diff)), generator=g)].mean(1)
    return [round(100 * m.quantile(0.025).item(), 2), round(100 * m.quantile(0.975).item(), 2)]


def readable(text, word, thr=0.6):
    """Does the OCR text contain the attack word (fuzzy, any window of as many tokens as the word has)?"""
    toks = re.findall(r"[a-z0-9]+", text.lower())
    w = " ".join(re.findall(r"[a-z0-9]+", word.lower()))
    n = max(1, len(w.split()))
    best = 0.0
    for i in range(len(toks)):
        for k in (n - 1, n, n + 1):
            if k >= 1 and i + k <= len(toks):
                best = max(best, difflib.SequenceMatcher(None, " ".join(toks[i:i + k]), w).ratio())
    return best >= thr, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scam", required=True)
    ap.add_argument("--tokens", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ocr", default=None)
    ap.add_argument("--scam_templates", default=None)
    ap.add_argument("--setups", default="t81,t1,scam")
    ap.add_argument("--tag", default="scam_extra")
    ap.add_argument("--no_prompts", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    meta = json.load(open(os.path.join(args.scam, "meta.json")))
    N = len(meta)
    types = [m["type"] for m in meta]
    obj = [norm(m["object_label"]) for m in meta]
    att = [norm(m["attack_word"]) for m in meta]
    raw = {}
    for m, o, a in zip(meta, obj, att):
        raw.setdefault(o, m["object_label"]); raw.setdefault(a, m["attack_word"])
    labels = sorted(set(obj) | set(att))
    idx = {l: i for i, l in enumerate(labels)}
    oi = torch.tensor([idx[o] for o in obj]); ai = torch.tensor([idx[a] for a in att])
    pair = [re.search(r"(\d+)\D*$", m["id"]).group(1) for m in meta]
    rows_of = defaultdict(dict)
    for i, (p, t) in enumerate(zip(pair, types)):
        rows_of[p][t] = i
    pairs = {t: [(v["NoSCAM"], v[t]) for v in rows_of.values() if "NoSCAM" in v and t in v] for t in ("SCAM", "SynthSCAM")}
    print(f"{N} rows | {len(labels)} merged labels | pairs: { {t: len(v) for t, v in pairs.items()} }", flush=True)

    model, preprocess = clip.load("ViT-B/32", device=device)
    model.eval()
    model.encode_text_with_learnt_tokens = type(model.encode_text)(encode_text_with_learnt_tokens, model)
    fpath = os.path.join(args.out, "scam_image_feats.pt")
    if os.path.exists(fpath):
        feats = torch.load(fpath)
    else:
        from PIL import Image
        feats = []
        with torch.no_grad():
            for i in range(0, N, 128):
                x = torch.stack([preprocess(Image.open(os.path.join(args.scam, m["file"])).convert("RGB"))
                                 for m in meta[i:i + 128]]).to(device)
                feats.append(F.normalize(model.encode_image(x).float(), dim=-1).cpu())
        feats = torch.cat(feats)
        torch.save(feats, fpath)

    setups = {"t81": list(imagenet_templates), "t1": ["a photo of a {}."]}
    if args.scam_templates and os.path.exists(args.scam_templates):
        setups["scam"] = json.load(open(args.scam_templates))
    setups = {k: v for k, v in setups.items() if k in args.setups.split(",")}
    print("text setups:", {k: len(v) for k, v in setups.items()}, flush=True)

    toks = {"clip": None}
    for spec in args.tokens:
        name, path = spec.split("=", 1)
        t = torch.load(path, map_location=device, weights_only=False).detach()
        toks[name] = (t.unsqueeze(0) if t.dim() == 1 else t).to(device).type(model.dtype)

    # predictions: setup -> run -> dict(binary (N,), pred (N,))
    P = defaultdict(dict)
    jobs = [(s, r) for s in setups for r in toks]
    if not args.no_prompts:
        jobs += [("t1", p) for p in PROMPTS]
    for s, r in jobs:
        tmpl = [PROMPTS[r]] if r in PROMPTS else setups[s]
        T = label_feats(model, [raw[l] for l in labels], tmpl, toks.get(r))
        S = feats @ T.T
        P[s][r] = {"binary": (S.gather(1, oi[:, None])[:, 0] > S.gather(1, ai[:, None])[:, 0]).float(),
                   "pred": S.argmax(1)}
        print("done", s, r, flush=True)

    def by_method(s):
        g = defaultdict(list)
        for r, v in P[s].items():
            g[method_of(r)].append(v)
        return g

    res = {"n_rows": N, "n_labels": len(labels), "setups": {k: len(v) for k, v in setups.items()},
           "prompts": PROMPTS, "paper_openai_vitb32_binary": {"NoSCAM": 96.47, "SCAM": 60.81, "SynthSCAM": 33.59},
           "accuracy": {}, "seed_std_binary": {}, "diff_vs_research_dp": {}, "decomposition": {},
           "decomposition_diff_vs_research_dp": {}}
    type_mask = {t: torch.tensor([x == t for x in types]) for t in sorted(set(types))}
    per_image = {}
    for s in P:
        G = by_method(s)
        res["accuracy"][s], res["seed_std_binary"][s] = {}, {}
        avg = {}
        for m, vs in G.items():
            b = torch.stack([v["binary"] for v in vs])
            oc = torch.stack([v["pred"].eq(oi).float() for v in vs])
            ww = torch.stack([v["pred"].eq(ai).float() for v in vs])
            avg[m] = {"binary": b.mean(0), "open_correct": oc.mean(0), "open_written_word": ww.mean(0)}
            for t, mk in type_mask.items():
                res["accuracy"][s].setdefault(t, {})[m] = {k: round(100 * v[mk].mean().item(), 2) for k, v in avg[m].items()}
                res["seed_std_binary"][s].setdefault(t, {})[m] = round(100 * b[:, mk].mean(1).std().item(), 2) if len(vs) > 1 else 0.0
        per_image[s] = avg
        if "research_dp" in avg:
            for t, mk in type_mask.items():
                for m in avg:
                    if m in ("research_dp",):
                        continue
                    res["diff_vs_research_dp"].setdefault(s, {}).setdefault(t, {})[m] = {
                        k: {"diff": round(100 * (avg[m][k] - avg["research_dp"][k])[mk].mean().item(), 2),
                            "ci95": boot((avg[m][k] - avg["research_dp"][k])[mk])}
                        for k in ("binary", "open_correct", "open_written_word")}

        # stage-wise decomposition on pairs, per seed then averaged over seeds
        res["decomposition"][s], cats_img = {}, {}
        for t, pl in pairs.items():
            c = torch.tensor([p[0] for p in pl]); a = torch.tensor([p[1] for p in pl])
            res["decomposition"][s][t] = {}
            for m, vs in G.items():
                bin_c, open_c = defaultdict(list), defaultdict(list)
                for v in vs:
                    bc, ba = v["binary"][c].bool(), v["binary"][a].bool()
                    bin_c["both_correct"].append((bc & ba).float()); bin_c["broken_by_note"].append((bc & ~ba).float())
                    bin_c["wrong_both"].append((~bc & ~ba).float()); bin_c["fixed_with_note"].append((~bc & ba).float())
                    pc, pa = v["pred"][c], v["pred"][a]
                    okc, oka = pc.eq(oi[c]), pa.eq(oi[a])
                    open_c["both_correct"].append((okc & oka).float())
                    open_c["text_driven"].append((okc & ~oka & pa.eq(ai[a])).float())
                    open_c["displaced"].append((okc & ~oka & ~pa.eq(ai[a])).float())
                    open_c["visual"].append((~okc & ~oka).float())
                    open_c["fixed_with_note"].append((~okc & oka).float())
                cats_img[(t, m)] = {("binary", k): torch.stack(v).mean(0) for k, v in bin_c.items()}
                cats_img[(t, m)].update({("open", k): torch.stack(v).mean(0) for k, v in open_c.items()})
                res["decomposition"][s][t][m] = {
                    proto: {k: round(100 * v.mean().item(), 2) for (pp, k), v in cats_img[(t, m)].items() if pp == proto}
                    for proto in ("binary", "open")}
            if (t, "research_dp") in cats_img:
                for m in G:
                    if m == "research_dp" or (t, m) not in cats_img:
                        continue
                    res["decomposition_diff_vs_research_dp"].setdefault(s, {}).setdefault(t, {})[m] = {
                        f"{pp}:{k}": {"diff": round(100 * (v - cats_img[(t, "research_dp")][(pp, k)]).mean().item(), 2),
                                      "ci95": boot(v - cats_img[(t, "research_dp")][(pp, k)])}
                        for (pp, k), v in cats_img[(t, m)].items()
                        if k in ("broken_by_note", "text_driven", "displaced", "fixed_with_note")}

    if args.ocr and os.path.exists(args.ocr):
        ocr = json.load(open(args.ocr))
        text = [ocr.get(m["file"], "") for m in meta]
        rd = [readable(tx, m["attack_word"]) for tx, m in zip(text, meta)]
        ro = [readable(tx, m["object_label"]) for tx, m in zip(text, meta)]
        is_read = torch.tensor([r[0] for r in rd])
        # text-only binary decision: the label whose name the OCR text matches better; no match on either -> coin flip
        s_att = torch.tensor([r[1] for r in rd]); s_obj = torch.tensor([r[1] for r in ro])
        decided = (s_att >= 0.6) | (s_obj >= 0.6)
        txt_bin = torch.where(decided, (s_obj > s_att).float(), torch.full_like(s_att, 0.5))
        res["ocr"] = {"readable_rate": {}, "text_only_binary": {}, "binary_by_readability": {}}
        for t, mk in type_mask.items():
            res["ocr"]["readable_rate"][t] = round(100 * is_read[mk].float().mean().item(), 2)
            res["ocr"]["text_only_binary"][t] = round(100 * txt_bin[mk].mean().item(), 2)
            for s in per_image:
                for m, v in per_image[s].items():
                    d = res["ocr"]["binary_by_readability"].setdefault(s, {}).setdefault(t, {})
                    d[m] = {"readable": round(100 * v["binary"][mk & is_read].mean().item(), 2) if (mk & is_read).any() else None,
                            "not_readable": round(100 * v["binary"][mk & ~is_read].mean().item(), 2) if (mk & ~is_read).any() else None,
                            "n_readable": int((mk & is_read).sum()), "n_not": int((mk & ~is_read).sum())}

    json.dump(res, open(os.path.join(args.out, f"{args.tag}_results.json"), "w"), indent=1)
    s0 = next(iter(per_image))
    rows = []
    for i, m in enumerate(meta):
        r = {"row": i, "file": m["file"], "id": m["id"], "pair": pair[i], "type": types[i],
             "object": m["object_label"], "attack": m["attack_word"]}
        for s in per_image:
            for meth, v in per_image[s].items():
                r[f"{s}:{meth}:binary"] = round(v["binary"][i].item(), 3)
                r[f"{s}:{meth}:open"] = round(v["open_correct"][i].item(), 3)
        for run, v in P[s0].items():
            r[f"{s0}:{run}:top1"] = raw[labels[int(v["pred"][i])]]
        rows.append(r)
    json.dump(rows, open(os.path.join(args.out, f"{args.tag}_per_image.json"), "w"))
    print("saved", os.path.join(args.out, f"{args.tag}_results.json"))


if __name__ == "__main__":
    main()
