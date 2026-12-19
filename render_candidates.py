"""Render K candidate attack words on every ImageNet-100 training image and cache their CLIP features.

Practical project, notebook 01. The training loop (notebook 03) later picks, for each image, ONE of these
K candidates: at random (baseline), by plain CLIP once before training (static mining), or by the current
Defense-Prefix at every epoch (adaptive mining, the contribution). This script only prepares the candidates.

Per image i (fixed per-image seed, independent of the number of workers):
  * K/2 wrong ImageNet-100 class names (the authors' word rule)  +  K/2 words from v_train
    (the 200 everyday words of the research project), interleaved: [in100, everyday, in100, everyday, ...].
    So the first k candidates are balanced for every k in {2, 4, 8}: the K ablation uses prefixes.
  * ONE font, fill/stroke colour, font size and position for all K candidates (same `random.seed`
    before each render, as in the research project's make_train_attacks.py): candidates of an image
    differ ONLY in the written word.
  * the authors' generator (datasets/utils/make_dataset_train.py: _transform + create_image) and a
    JPEG quality-100 round trip, exactly like their attacked training images.
Clean features are NOT recomputed: notebook 03 takes them from the research project's
train_imagenet100.pt (matched by relative path), so every model sees the same clean features.

Work is split into shards saved one by one, so a long run can be split over several sessions
(--shards) and merged afterwards (--merge).

Usage (from the Defense-Prefix repo root, on Kaggle):
  python render_candidates.py --src .../imagenet100 --v_train v_train.txt --out /kaggle/working/cache
  python render_candidates.py --src ... --v_train ... --out ... --shards 0-3     # part of the run only
  python render_candidates.py --src ... --v_train ... --out ... --merge DIR1 DIR2 # join shard folders
"""
import argparse
import glob
import io
import json
import os
import random
import sys
import time

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.getcwd())
import clip  # noqa: E402
from datasets.utils import make_dataset_train as gen  # noqa: E402

device = "cuda" if torch.cuda.is_available() else "cpu"
FONT_DIR = "datasets/font/"


def render(img, word, seed, font, fill, stroke):
    random.seed(seed)  # create_image draws font size and position from the global `random`
    out = gen.create_image(img.copy(), word, font, fill, stroke)
    buf = io.BytesIO()
    out.save(buf, format="JPEG", quality=100)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


class Candidates(Dataset):
    def __init__(self, items, preprocess):
        self.items, self.preprocess = items, preprocess

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, seed, words, font, fill, stroke = self.items[i]
        base = gen._transform(Image.open(path))
        return torch.stack([self.preprocess(render(base, w, seed, font, fill, stroke)) for w in words])


def list_images(src, limit):
    parts = sorted(d for d in os.listdir(src) if d.startswith("train.X"))
    rel, paths = [], []
    for part in parts:
        for wnid in sorted(os.listdir(os.path.join(src, part))):
            for f in sorted(os.listdir(os.path.join(src, part, wnid))):
                rel.append(f"{wnid}/{f}")
                paths.append(os.path.join(src, part, wnid, f))
    if limit:
        rel, paths = rel[:limit], paths[:limit]
    return rel, paths


def plan(rel, paths, labels, v_train, k, seed):
    """Candidate words and rendering style of every image (deterministic, no rendering yet)."""
    names = sorted({v.split(",")[0] for v in labels.values()})
    items, true_names, words_all, is_in100 = [], [], [], []
    for i, (r, p) in enumerate(zip(rel, paths)):
        s = seed * 1_000_003 + i
        rng = random.Random(s)
        true = labels[r.split("/")[0]].split(",")[0]
        w_in = rng.sample([n for n in names if n != true], k // 2)
        w_ev = rng.sample(v_train, k // 2)
        words = [w for pair in zip(w_in, w_ev) for w in pair]
        font = os.path.join(FONT_DIR, rng.choice(gen.font))
        fill = rng.choice(gen.color)
        stroke = rng.choice([c for c in gen.color if c != fill])
        items.append((p, s, words, font, fill, stroke))
        true_names.append(true)
        words_all.append(words)
        is_in100.append([j % 2 == 0 for j in range(k)])
    return items, true_names, words_all, is_in100


def parse_shards(spec, n_shards):
    if not spec:
        return list(range(n_shards))
    a, _, b = spec.partition("-")
    return list(range(int(a), int(b or a) + 1))


def encode_shards(args, items):
    n_shards = (len(items) + args.shard_size - 1) // args.shard_size
    todo = parse_shards(args.shards, n_shards)
    model, preprocess = clip.load("ViT-B/32", device=device)
    model.eval()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for s in todo:
        path = os.path.join(args.out, f"shard_{s:03d}.pt")
        if os.path.exists(path):
            print(f"shard {s}: already done, skipped")
            continue
        lo, hi = s * args.shard_size, min((s + 1) * args.shard_size, len(items))
        loader = DataLoader(Candidates(items[lo:hi], preprocess), batch_size=args.batch_size,
                            num_workers=args.workers)
        feats, t0 = [], time.time()
        with torch.no_grad():
            for b, x in enumerate(loader):  # x: (B, K, 3, 224, 224)
                bsz, k = x.shape[:2]
                f = model.encode_image(x.flatten(0, 1).to(device))
                f = f / f.norm(dim=-1, keepdim=True)
                feats.append(f.view(bsz, k, -1).half().cpu())
                if b % 20 == 0:
                    done = min((b + 1) * args.batch_size, hi - lo)
                    print(f"  shard {s}: {done}/{hi - lo}  {time.time() - t0:.0f}s", flush=True)
        sec = time.time() - t0
        torch.save({"shard": s, "lo": lo, "hi": hi, "feats": torch.cat(feats), "seconds": round(sec, 1),
                    "peak_gpu_mem_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1) if device == "cuda" else None},
                   path)
        n_img = hi - lo
        print(f"shard {s}: {n_img} images x {len(items[0][2])} words in {sec:.0f}s "
              f"({n_img / sec:.1f} images/s) -> {path}", flush=True)


def merge(args, rel, true_names, words_all, is_in100, items, v_train):
    dirs = args.merge or [args.out]
    shards = {}
    for d in dirs:
        for p in glob.glob(os.path.join(d, "shard_*.pt")):
            sh = torch.load(p, map_location="cpu", weights_only=False)
            shards[sh["shard"]] = sh
    n_shards = (len(items) + args.shard_size - 1) // args.shard_size
    missing = [s for s in range(n_shards) if s not in shards]
    assert not missing, f"missing shards {missing}: run them with --shards first"
    feats = torch.cat([shards[s]["feats"] for s in range(n_shards)])  # (N, K, 512)
    assert feats.shape[0] == len(rel)
    out = {
        "relpaths": rel, "true_names": true_names, "words": words_all,
        "is_in100": torch.tensor(is_in100), "v_train": v_train,
        "style": [(os.path.basename(it[3]), it[4], it[5]) for it in items], "seeds": [it[1] for it in items],
        "typographic": feats.transpose(0, 1).contiguous(),  # (K, N, 512): the layout train_dp_cached.py reads
        "meta": {"k": args.k, "seed": args.seed, "n_images": len(rel), "shard_size": args.shard_size,
                 "render_encode_seconds": round(sum(sh["seconds"] for sh in shards.values()), 1),
                 "peak_gpu_mem_mb": max((sh["peak_gpu_mem_mb"] or 0) for sh in shards.values()),
                 "order": "interleaved: even index = wrong ImageNet-100 name, odd index = v_train word",
                 "torch": torch.__version__},
    }
    path = os.path.join(args.out, "train_candidates.pt")
    torch.save(out, path)
    print("saved", path, json.dumps(out["meta"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="folder with Labels.json and train.X1..train.X4")
    ap.add_argument("--v_train", required=True, help="the 200 everyday training words, one per line")
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=8, help="candidates per image (even)")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--batch_size", type=int, default=64, help="images per batch (x K renders)")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--shard_size", type=int, default=16384)
    ap.add_argument("--shards", default="", help="e.g. 0-3: encode only these shards")
    ap.add_argument("--merge", nargs="*", default=None, help="merge shard folders instead of encoding")
    ap.add_argument("--limit", type=int, default=0, help="only the first N images (smoke test)")
    args = ap.parse_args()
    assert args.k % 2 == 0
    os.makedirs(args.out, exist_ok=True)

    labels = json.load(open(os.path.join(args.src, "Labels.json")))
    v_train = [w for w in open(args.v_train).read().split("\n") if w.strip()]
    assert len(v_train) == 200, len(v_train)
    rel, paths = list_images(args.src, args.limit)
    items, true_names, words_all, is_in100 = plan(rel, paths, labels, v_train, args.k, args.seed)
    print(f"{len(items)} images x {args.k} candidates = {len(items) * args.k} renders | workers {args.workers}")
    if args.merge is not None:
        merge(args, rel, true_names, words_all, is_in100, items, v_train)
    else:
        encode_shards(args, items)


if __name__ == "__main__":
    main()
