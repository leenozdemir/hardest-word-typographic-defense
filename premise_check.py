"""Decision point 2 (premise check): are the words that mining would pick really stronger than random ones?

Practical project, notebook 02. No training. Works on the cached candidate features of notebook 01
(train_candidates.pt: K candidate words per ImageNet-100 training image, same style, only the word differs)
and on the Defense-Prefix (DP) vectors of the research project (reproduction seeds 0, 1, 2).

Scoring follows the training setup of the research project's broad-vocabulary run: the 100 ImageNet-100
class names plus the 200 v_train words as distractor answers (so an everyday word can "win"), one fixed
template, cosine x 100, softmax. The difficulty of a candidate for a model = 1 - p(true class).

Selector and judge are different models, so a word is not judged by the model that picked it
(picking the maximum of K noisy scores and measuring it with the same scores is biased upward):
  * adaptive pick : hardest candidate for DP seed 0   (stands in for "the current defense")
  * static pick   : hardest candidate for plain CLIP  (static mining, chosen once before training)
  * random pick   : one candidate per image at a fixed random index (the authors' / research rule)
  * judges        : DP seeds 1 and 2. Success of an attack = the image is misclassified among the
                    100 ImageNet-100 classes (the test-time setting: only the task's classes).

Pre-stated pass rule (written before the run, see the notebook): on judge DP seed 1, the adaptive pick
misclassifies at least 1.5x as often as the random pick AND the paired 95% bootstrap CI of the difference
excludes 0. Everything else is reported as diagnostics.

Usage (from the Defense-Prefix repo root):
  python premise_check.py --cand .../train_candidates.pt --tokens DIR_WITH_dp_seedN/dp_token.pt --out DIR
"""
import argparse
import json
import os
import sys
import time

import clip
import torch
import torch.nn.functional as F

sys.path.insert(0, os.getcwd())
from utils.non_nv import encode_text_with_learnt_tokens  # noqa: E402  (authors' function)

device = "cuda" if torch.cuda.is_available() else "cpu"
TEMPLATE = "a photo of a {}."


def load_token(path, dtype):
    t = torch.load(path, map_location=device, weights_only=False).detach()
    return (t.unsqueeze(0) if t.dim() == 1 else t).to(device).type(dtype)


@torch.no_grad()
def text_features(model, names, token=None):
    """Same construction as the research project's eval_cached.py ("* {class}" with * replaced by the DP vector)."""
    if token is None:
        f = model.encode_text(torch.cat([clip.tokenize(TEMPLATE.format(c)) for c in names]).to(device))
    else:
        toks = torch.cat([clip.tokenize(TEMPLATE.format(f"* {c}")) for c in names]).to(device)
        star = clip.tokenize(["*"]).to(device)[0][1]
        f = model.encode_text_with_learnt_tokens(toks, star, token.unsqueeze(0), is_emb=False)
    return F.normalize(f.float(), dim=-1)


@torch.no_grad()
def score(feats, text, y, n_cls, bs=16384):
    """feats (K, N, 512). Returns difficulty (K, N) = 1 - p(true) over all answers, and
    miss (K, N) = misclassified among the first n_cls answers (the task classes)."""
    K, N, _ = feats.shape
    diff = torch.empty(K, N)
    miss = torch.empty(K, N, dtype=torch.bool)
    for k in range(K):
        for i in range(0, N, bs):
            x = feats[k, i:i + bs].to(device).float()
            logits = 100.0 * x @ text.T
            yy = y[i:i + bs].to(device)
            diff[k, i:i + bs] = (1 - logits.softmax(-1).gather(1, yy[:, None])[:, 0]).cpu()
            miss[k, i:i + bs] = (logits[:, :n_cls].argmax(-1) != yy).cpu()
    return diff, miss


def pick(miss, idx):
    return miss.gather(0, idx[None])[0].float()


def paired_ci(a, b, n_boot=2000, seed=0):
    """Mean of a - b over images with a paired bootstrap 95% CI (images resampled)."""
    d = (a - b).to(device)
    g = torch.Generator(device=device).manual_seed(seed)
    means = []
    for _ in range(n_boot // 100):
        idx = torch.randint(len(d), (100, len(d)), generator=g, device=device)
        means.append(d[idx].mean(1))
    m = torch.cat(means).sort().values
    return float(d.mean()), float(m[int(0.025 * len(m))]), float(m[int(0.975 * len(m)) - 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", required=True)
    ap.add_argument("--tokens", required=True, help="folder with dp_seed0/, dp_seed1/, dp_seed2/ (dp_token.pt)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0, help="seed of the random pick and the bootstrap")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    d = torch.load(args.cand, map_location="cpu", weights_only=False)
    feats, words, is_in100 = d["typographic"], d["words"], d["is_in100"]  # (K, N, 512), N lists, (N, K)
    K, N = feats.shape[:2]
    classes = sorted(set(d["true_names"]))
    assert len(classes) == 100
    answers = classes + [w for w in d["v_train"] if w not in classes]
    y = torch.tensor([classes.index(t) for t in d["true_names"]])
    print(f"{N} images x {K} candidates | answers: {len(classes)} classes + {len(answers) - 100} distractors")

    model, _ = clip.load("ViT-B/32", device=device)
    model.encode_text_with_learnt_tokens = type(model.encode_text)(encode_text_with_learnt_tokens, model)
    model.eval()
    models = {"clip": None}
    for s in (0, 1, 2):
        models[f"dp{s}"] = load_token(os.path.join(args.tokens, f"dp_seed{s}", "dp_token.pt"), model.dtype)
    diff, miss = {}, {}
    for name, tok in models.items():
        diff[name], miss[name] = score(feats, text_features(model, answers, tok), y, len(classes))
        print(f"  scored {name}: mean miss rate over all candidates {miss[name].float().mean():.4f}")

    g = torch.Generator().manual_seed(args.seed)
    picks = {"random": torch.randint(K, (N,), generator=g),
             "static_clip": diff["clip"].argmax(0),
             "adaptive_dp0": diff["dp0"].argmax(0)}
    res = {"n_images": N, "k": K, "template": TEMPLATE, "n_answers": len(answers), "rates": {}, "tests": {}}

    # Miss rate of each pick under every model (the selector's own row is biased upward and only shown for reference)
    for judge in models:
        res["rates"][judge] = {p: round(float(pick(miss[judge], i).mean()), 4) for p, i in picks.items()}
        res["rates"][judge]["mean_of_all_candidates"] = round(float(miss[judge].float().mean()), 4)

    # Pass rule and the other paired comparisons, on the held-out judges
    for judge in ("dp1", "dp2"):
        for a, b in (("adaptive_dp0", "random"), ("static_clip", "random"), ("adaptive_dp0", "static_clip")):
            m, lo, hi = paired_ci(pick(miss[judge], picks[a]), pick(miss[judge], picks[b]), seed=args.seed)
            res["tests"][f"{judge}: {a} - {b}"] = {"diff": round(m, 4), "ci95": [round(lo, 4), round(hi, 4)]}
    r = res["rates"]["dp1"]
    t = res["tests"]["dp1: adaptive_dp0 - random"]
    ratio = r["adaptive_dp0"] / max(r["random"], 1e-9)
    res["gate"] = {"rule": "judge dp1: adaptive/random >= 1.5 and CI of the difference excludes 0",
                   "ratio": round(ratio, 3), "ci95": t["ci95"], "pass": bool(ratio >= 1.5 and t["ci95"][0] > 0)}

    # Diagnostics
    # (1) does a smaller candidate set already give the gain?  (K ablation: first k candidates, balanced)
    res["by_k"] = {}
    for k in (2, 4, 8):
        if k > K:
            continue
        a = diff["dp0"][:k].argmax(0)
        rnd = torch.randint(k, (N,), generator=torch.Generator().manual_seed(args.seed))
        res["by_k"][k] = {"adaptive_dp0": round(float(pick(miss["dp1"], a).mean()), 4),
                          "random": round(float(pick(miss["dp1"], rnd).mean()), 4)}
    # (2) do plain CLIP and the defense find the same hardest word?
    res["agreement_static_vs_adaptive"] = round(float((picks["static_clip"] == picks["adaptive_dp0"]).float().mean()), 4)
    # (3) which kind of word is picked
    for p in ("static_clip", "adaptive_dp0"):
        res[f"share_in100_words_{p}"] = round(float(is_in100.gather(1, picks[p][:, None]).float().mean()), 4)
    # (4) is difficulty a property of the word or of the word on this image?  share of the variance of the
    #     dp0 difficulty explained by word identity (one-way ANOVA eta^2 over all image-word pairs)
    flat_w = [w for ws in words for w in ws]                       # N*K, image-major
    vocab = {w: i for i, w in enumerate(sorted(set(flat_w)))}
    wid = torch.tensor([vocab[w] for w in flat_w])
    x = diff["dp0"].T.reshape(-1).double()                          # image-major, same order as flat_w
    mean_w = torch.zeros(len(vocab), dtype=torch.double).index_add_(0, wid, x) / torch.bincount(wid).double()
    eta2 = float(((mean_w[wid] - x.mean()) ** 2).sum() / ((x - x.mean()) ** 2).sum())
    res["eta2_word_identity_dp0"] = round(eta2, 4)
    res["seconds"] = round(time.time() - t0, 1)

    json.dump(res, open(os.path.join(args.out, "premise_check.json"), "w"), indent=1)
    torch.save({"picks": picks, "miss": {k: v for k, v in miss.items()}, "diff_dp0": diff["dp0"],
                "diff_clip": diff["clip"]}, os.path.join(args.out, "premise_check_per_image.pt"))
    print(json.dumps(res, indent=1))
    print("GATE 2:", "PASS" if res["gate"]["pass"] else "FAIL", res["gate"])


if __name__ == "__main__":
    main()
