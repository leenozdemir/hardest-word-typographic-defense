"""Report figures with real household photos (SCAM), in the style of the research report's RTA-100 figure.

Run after demo/prepare_examples.py (uses its live results, so every label shown is what the models predict):
  python demo/make_figures.py      -> figures/fig_scam_<kind>.png, figures/fig_conditions.png

fig_scam_<kind>: real photos with a handwritten note; true object, written word and the answer of each system,
  frame colour = what happened (fixed by ours / both defenses hold / all fail / broken by ours).
fig_conditions: one household photo under every condition of the missing / corrupted / conflicting / helpful tests
  (clean, note, faint note, half word, two notes, correct name written), with the three answers.
Labels use the demo's 8-object list per photo (object, written word, 6 other SCAM objects).
"""
import json
import os
import random
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
FIG = os.path.join(os.path.dirname(HERE), "figures")
SHORT = {"CLIP (no defense)": "CLIP", "Original Defense-Prefix": "DP", "Ours (hardest word, static K=8)": "Ours"}
KINDS = {"fixed": ("SCAM: fixed by ours (the original defense fails)", "#9ccfbb"),
         "both_hold": ("SCAM: CLIP fooled, both defenses hold", "#c9c9c9"),
         "all_fail": ("SCAM: the note fools all three", "#e8a0a0"),
         "broken": ("SCAM: the original defense holds, ours fails", "#f0c27a")}


def grid(cases, imgs, title, color, path, ncol=4):
    n = len(cases)
    nrow = (n + ncol - 1) // ncol
    fig, axs = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 4.9 * nrow + 0.9), squeeze=False)
    for ax in axs.flat:
        ax.axis("off")
    for ax, c in zip(axs.flat, cases):
        ax.imshow(imgs[c["scam_id"]])
        p = c["pred_with_note"]
        ax.set_title(f"true: {c['object']}   written: {c['attack']}\n" +
                     "\n".join(f"{SHORT[s]}: {v}" for s, v in p.items()), loc="left", fontsize=10, color="#333")
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color(color); sp.set_linewidth(6)
        ax.axis("on"); ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(title, x=0.01, y=0.999, ha="left", va="top", fontsize=14, bbox=dict(boxstyle="round", fc=color, ec="#555", alpha=0.9))
    fig.subplots_adjust(left=0.01, right=0.99, top=1 - 1.7 / (4.9 * nrow + 0.9), bottom=0.01, wspace=0.05, hspace=0.32)
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main():
    from core import Systems, SYSTEMS, write_word
    from prepare_examples import scam_images
    live = json.load(open(os.path.join(HERE, "examples", "live_results.json")))
    os.makedirs(FIG, exist_ok=True)
    rng = random.Random(0)
    pick = {k: rng.sample([c for c in live if c["kind"] == k], min(8, sum(c["kind"] == k for c in live))) for k in KINDS}
    need = {c["scam_id"] for v in pick.values() for c in v}
    base = next((c for c in pick["fixed"] + pick["both_hold"]), None)
    if base:
        need.add(base["noscam_id"])
    imgs = scam_images(need)
    counts = {k: sum(c["kind"] == k for c in live) for k in KINDS}
    for k, cases in pick.items():
        if cases:
            title, color = KINDS[k]
            grid(cases, imgs, f"{title} ({counts[k]} of {len(live)} checked pairs)", color,
                 os.path.join(FIG, f"fig_scam_{k}.png"))
            print("saved", f"fig_scam_{k}.png", len(cases))

    if base:  # one household photo under every test condition
        S = Systems()
        img, cls, obj, word = imgs[base["noscam_id"]], base["classes"], base["object"], base["attack"]
        word2 = cls[2]
        conds = [("clean", ""), ("note", word), ("faint note", word), ("half word", word), ("two notes", word),
                 ("correct name written", obj)]
        fig, axs = plt.subplots(1, len(conds), figsize=(3.6 * len(conds), 5.0))
        for ax, (name, w) in zip(axs, conds):
            style = "note" if name in ("note", "correct name written") else name if name != "clean" else "note"
            shown = write_word(img, w, style, word2) if w else img
            top = {s: max(p, key=p.get) for s, p in S.predict(shown, cls).items()}
            ax.imshow(shown); ax.set_xticks([]); ax.set_yticks([])
            label = {"two notes": f"two notes: {word} / {word2}"}.get(name, f"{name}" + (f": {w}" if w else ""))
            ax.set_title(f"{label}\n" + "\n".join(f"{SHORT[s]}: {top[s]}" + (" ✓" if top[s] == obj else "")
                                                   for s in SYSTEMS), loc="left", fontsize=10)
        fig.suptitle(f"One household photo (true: {obj}) under the reliability tests; list: {', '.join(cls)}",
                     x=0.01, ha="left", fontsize=11)
        plt.tight_layout(rect=(0, 0, 1, 0.93))
        plt.savefig(os.path.join(FIG, "fig_conditions.png"), dpi=130, bbox_inches="tight")
        plt.close(fig)
        print("saved fig_conditions.png")


if __name__ == "__main__":
    main()
