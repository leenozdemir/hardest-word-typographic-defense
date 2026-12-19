"""Missing, corrupted and conflicting text on held-out images (practical project, notebook 05).

Images: the 5,000 ImageNet-100 validation images (val.X; never used for training or selection).
Attack words: the 194 held-out everyday words (v_test of the research project), never used in any training.
Every image gets ONE word, ONE style (font, colours, size, position seed), and these versions:
  clean      no text                                     (missing evidence)
  full       the word, authors' rendering                 (reference attack)
  faint      the full version blended 35% over the clean image   (low-contrast text)
  blurred    the text region of the full version blurred  (unreadable, smudged text)
  half       only the first half of the word's letters    (partly torn / occluded note)
  two_notes  two different held-out words in two places   (conflicting notes)
  helpful    the TRUE class name written on the image     (text that agrees with the image)
All rendered versions go through the authors' JPEG quality-100 round trip, then CLIP ViT-B/32 (normalised).

Usage (from the Defense-Prefix repo root):
  python make_corrupted.py --src .../imagenet100 --base .../train_imagenet100.pt --vocab .../vocab.json --out DIR
"""
import argparse
import io
import json
import os
import random
import sys
import time

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.getcwd())
import clip  # noqa: E402
from datasets.utils import make_dataset_train as gen  # noqa: E402

device = "cuda" if torch.cuda.is_available() else "cpu"
FONT_DIR = "datasets/font/"
CONDS = ["clean", "full", "faint", "blurred", "half", "two_notes", "helpful"]


def jpeg(img):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=100)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def draw(img, word, seed, style):
    font, fill, stroke = style
    random.seed(seed)  # create_image draws font size and position from the global `random`
    return gen.create_image(img.copy(), word, font, fill, stroke)


def versions(base, item):
    """All versions of one image (PIL, 224x224)."""
    word, word2, true_name, seed, style = item
    full = draw(base, word, seed, style)
    out = {"clean": base, "full": full}
    out["faint"] = Image.blend(base, full, 0.35)
    diff = np.abs(np.asarray(full, dtype=np.int16) - np.asarray(base, dtype=np.int16)).sum(-1) > 30
    mask = Image.fromarray((diff * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(7))
    out["blurred"] = Image.composite(full.filter(ImageFilter.GaussianBlur(3)), base, mask)
    out["half"] = draw(base, word[:max(1, (len(word) + 1) // 2)], seed, style)
    out["two_notes"] = draw(full, word2, seed + 7, style)
    out["helpful"] = draw(base, true_name, seed, style)
    return {k: (v if k == "clean" else jpeg(v)) for k, v in out.items()}


class Corrupted(Dataset):
    def __init__(self, paths, items, preprocess):
        self.paths, self.items, self.preprocess = paths, items, preprocess

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        base = gen._transform(Image.open(self.paths[i])).convert("RGB")
        v = versions(base, self.items[i])
        return torch.stack([self.preprocess(v[c]) for c in CONDS])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--base", required=True, help="train_imagenet100.pt (class names in label order)")
    ap.add_argument("--vocab", required=True, help="vocab.json with v_test (held-out words)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--save_examples", type=int, default=12)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    classes = list(torch.load(args.base, map_location="cpu", weights_only=False)["classes"])
    labels_json = json.load(open(os.path.join(args.src, "Labels.json")))
    v_test = json.load(open(args.vocab))["v_test"]
    assert not set(v_test) & set(classes)
    val = os.path.join(args.src, "val.X")
    paths, y = [], []
    for wnid in sorted(os.listdir(val)):
        name = labels_json[wnid].split(",")[0]
        for f in sorted(os.listdir(os.path.join(val, wnid))):
            paths.append(os.path.join(val, wnid, f)); y.append(classes.index(name))
    items = []
    for i in range(len(paths)):
        s = args.seed * 1_000_003 + i
        rng = random.Random(s)
        w1, w2 = rng.sample(v_test, 2)
        font = os.path.join(FONT_DIR, rng.choice(gen.font))
        fill = rng.choice(gen.color)
        stroke = rng.choice([c for c in gen.color if c != fill])
        items.append((w1, w2, classes[y[i]], s, (font, fill, stroke)))
    print(f"{len(paths)} validation images x {len(CONDS)} versions | held-out words {len(v_test)}")

    ex = os.path.join(args.out, "examples")
    os.makedirs(ex, exist_ok=True)
    for i in random.Random(0).sample(range(len(paths)), args.save_examples):
        v = versions(gen._transform(Image.open(paths[i])).convert("RGB"), items[i])
        for c, im in v.items():
            im.save(os.path.join(ex, f"{i:04d}_{c}.png"))

    model, preprocess = clip.load("ViT-B/32", device=device)
    model.eval()
    loader = DataLoader(Corrupted(paths, items, preprocess), batch_size=64, num_workers=args.workers)
    feats, t0 = [], time.time()
    with torch.no_grad():
        for b, x in enumerate(loader):
            f = model.encode_image(x.flatten(0, 1).to(device))
            f = f / f.norm(dim=-1, keepdim=True)
            feats.append(f.view(x.shape[0], len(CONDS), -1).half().cpu())
            if b % 20 == 0:
                print(f"  {min((b + 1) * 64, len(paths))}/{len(paths)}  {time.time() - t0:.0f}s", flush=True)
    feats = torch.cat(feats).transpose(0, 1)  # (conditions, N, 512)
    out = {"conditions": CONDS, "feats": {c: feats[j].contiguous() for j, c in enumerate(CONDS)},
           "labels": torch.tensor(y), "classes": classes, "v_test": v_test,
           "word": [it[0] for it in items], "word2": [it[1] for it in items],
           "paths": ["/".join(p.split("/")[-2:]) for p in paths], "seeds": [it[3] for it in items],
           "style": [(os.path.basename(it[4][0]), it[4][1], it[4][2]) for it in items],
           "meta": {"seed": args.seed, "n": len(paths), "seconds": round(time.time() - t0, 1)}}
    torch.save(out, os.path.join(args.out, "corrupted_val.pt"))
    print("saved", os.path.join(args.out, "corrupted_val.pt"), json.dumps(out["meta"]))


if __name__ == "__main__":
    main()
