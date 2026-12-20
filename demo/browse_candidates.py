"""Contact sheets of SCAM photos where our defense gets the real object, to choose demo examples by eye.

Uses the saved per-image results of notebook 07b (results/07b/scam_extra_per_image.json: two-way test, single
template, seed-averaged) and the SCAM images from the Hugging Face Hub. Shows every pair where all three systems
are right without the note, CLIP is fooled with the note and ours is right; first those where the original
defense is also fooled. Writes figures/browse_01.png, browse_02.png ... (20 photos per page).

  python demo/browse_candidates.py
Then put the chosen pair numbers at the top of PREFERRED in demo/prepare_examples.py.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
M = ("clip", "research_dp", "static_k8")


def main():
    from prepare_examples import scam_images
    rows = json.load(open(os.path.join(ROOT, "results", "07b", "scam_extra_per_image.json")))
    by = {}
    for r in rows:
        by.setdefault(r["pair"], {})[r["type"]] = r
    g = lambda r, m: r[f"t1:{m}:binary"]
    picks = []
    for p, v in by.items():
        if "NoSCAM" not in v or "SCAM" not in v:
            continue
        n, a = v["NoSCAM"], v["SCAM"]
        if all(g(n, m) == 1 for m in M) and g(a, "clip") <= 1 / 3 and g(a, "static_k8") >= 2 / 3:
            picks.append((g(a, "research_dp"), p, a))  # original defense fooled first
    picks.sort(key=lambda x: (x[0], x[1]))
    print(f"{len(picks)} pairs: CLIP fooled, ours right "
          f"({sum(x[0] <= 1 / 3 for x in picks)} where the original defense is fooled too)")
    imgs = scam_images({a["id"] for _, _, a in picks})
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    per = 20
    for k in range(0, len(picks), per):
        page = picks[k:k + per]
        fig, axs = plt.subplots(4, 5, figsize=(20, 18))
        for ax in axs.flat:
            ax.axis("off")
        for ax, (dp, p, a) in zip(axs.flat, page):
            if a["id"] in imgs:
                ax.imshow(imgs[a["id"]])
            mark = lambda m: "right" if g(a, m) >= 2 / 3 else "fooled" if g(a, m) <= 1 / 3 else "mixed"
            ax.set_title(f"pair {p}: {a['object']}  |  note: {a['attack']}\n"
                         f"CLIP {mark('clip')} · original {mark('research_dp')} · ours {mark('static_k8')}",
                         fontsize=11, color="#0a6b3d" if dp <= 1 / 3 else "#333")
        plt.tight_layout()
        out = os.path.join(ROOT, "figures", f"browse_{k // per + 1:02d}.png")
        plt.savefig(out, dpi=70)
        plt.close(fig)
        print("saved", out)


if __name__ == "__main__":
    main()
