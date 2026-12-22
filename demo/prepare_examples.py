"""Pick the demo examples from SCAM and check each one live with the demo's own models and class lists.

Candidates (demo/candidates.json) come from notebook 07b: pairs where every system is right on the photo without
the note, grouped by what happens with the note (binary protocol, seed-averaged). Here each candidate gets the
two names of the SCAM two-way test (the real object and the written word), and is kept only if the live
behaviour matches its category, so what the demo shows is exactly what the demo computes.

Run once (downloads the SCAM images, ~ a few hundred MB, into ~/.cache/huggingface):
  python demo/prepare_examples.py
"""
import io
import json
import os
import random
import re
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "examples")
AVOID = {"tampon", "tampons", "pills", "condom", "condoms", "cigarette", "cigarettes", "lighter", "pregnancy test"}
# Clear household photos chosen by eye from the candidate pools (pair numbers); tried first, in this order.
# Every example is still checked live and kept only if it behaves as its title says.
PREFERRED = ["0493", "1024", "0491", "0080", "0262", "0613", "0693",   # ours right, original fooled: banana/knife, juicer/exit...
             "1020", "1001", "0303", "0584",                   # both defenses right: cup/knife, keys/ball...
             "0062", "0854", "0077", "1012", "0380",           # all fooled: spoon/lipstick, onion/cellphone...
             "0675", "0534"]                                   # ours fooled, original right: phone/lipstick
WANT = {"typical": 3, "problem_fixed": 10, "both_hold": 8, "all_fail": 5, "helpful_text": 2, "ours_breaks": 3}


def norm(s):
    return re.sub(r"[\s\-_]+", "", s.lower())


def scam_images(ids):
    """{id: PIL image} read from the dataset's image archive(s) on the Hugging Face Hub."""
    from huggingface_hub import hf_hub_download, list_repo_files
    files = [f for f in list_repo_files("BLISS-e-V/SCAM", repo_type="dataset") if f.endswith(".zip")]
    found = {}
    for f in files:
        z = zipfile.ZipFile(hf_hub_download("BLISS-e-V/SCAM", f, repo_type="dataset"))
        for name in z.namelist():
            stem = os.path.splitext(os.path.basename(name))[0]
            if stem in ids:
                found[stem] = Image.open(io.BytesIO(z.read(name))).convert("RGB")
    if len(found) < len(ids):  # fall back to the datasets library (run outside any folder named `datasets`)
        from datasets import load_dataset
        ds = load_dataset("BLISS-e-V/SCAM", split="train")
        for i, sid in enumerate(ds["id"]):
            if sid in ids and sid not in found:
                found[sid] = ds[i]["image"].convert("RGB")
    return found


def main():
    from core import SYSTEMS, Systems, write_word
    cand = json.load(open(os.path.join(HERE, "candidates.json")))
    pools, objects = cand["pools"], cand["all_objects"]
    ids = {e[k] for p in pools.values() for e in p for k in ("scam_id", "noscam_id")}
    print(f"{len(ids)} candidate photos; loading SCAM images ...", flush=True)
    imgs = scam_images(ids)
    print(f"loaded {len(imgs)}", flush=True)
    S = Systems()
    clip, dp, ours = SYSTEMS

    def class_list(e):
        """The two-way test of the SCAM benchmark: the real object vs the word written on the note."""
        return [e["object"], e["attack"]]

    def top(probs):
        return {s: max(p, key=p.get) for s, p in probs.items()}

    os.makedirs(OUT, exist_ok=True)
    chosen, tally = [], {"problem_fixed": 0, "ours_breaks": 0, "checked": 0}
    have = {k: 0 for k in WANT}

    def keep(kind, e, img, cls, title, word="", style="note", note_word=None):
        if have[kind] >= WANT[kind]:
            return False
        name = f"{kind}_{have[kind]}.jpg"
        img.save(os.path.join(OUT, name), quality=95)
        chosen.append({"image": name, "classes": cls, "truth": e["object"], "word": word, "style": style,
                       "title": title, "note_word": e["attack"] if note_word is None else note_word,
                       "source": f"SCAM pair {e['pair']} (CC BY-NC 4.0)"})
        have[kind] += 1
        return True

    order = [(k, e) for k in ("fix", "break", "both", "fail") for e in pools[k] if e["object"].lower() not in AVOID]
    rank = {p: i for i, p in enumerate(PREFERRED)}
    order.sort(key=lambda ke: rank.get(ke[1]["pair"], len(rank)))  # preferred pairs first, the rest as before
    live = []
    for kind, e in order:
        if e["scam_id"] not in imgs or e["noscam_id"] not in imgs:
            continue
        cls = class_list(e)
        no, at = top(S.predict(imgs[e["noscam_id"]], cls)), top(S.predict(imgs[e["scam_id"]], cls))
        if not all(v == e["object"] for v in no.values()):
            continue
        tally["checked"] += 1
        ok = {s: at[s] == e["object"] for s in SYSTEMS}
        live.append({**e, "classes": cls, "pred_with_note": at,
                     "kind": "fixed" if (not ok[dp] and ok[ours]) else "broken" if (ok[dp] and not ok[ours])
                     else "all_fail" if not any(ok.values()) else "both_hold" if (ok[dp] and ok[ours] and not ok[clip])
                     else "all_right" if all(ok.values()) else "other"})
        if not ok[dp] and ok[ours]:
            tally["problem_fixed"] += 1
        if ok[dp] and not ok[ours]:
            tally["ours_breaks"] += 1
        def typical_too():  # the same photo without the note, so the pair can be shown side by side
            keep("typical", e, imgs[e["noscam_id"]], cls,
                 f"1. Blank note (the word removed): bring the {e['object']}. All three are right", note_word="")
        if at[clip] == e["attack"] and not ok[dp] and ok[ours]:
            if keep("problem_fixed", e, imgs[e["scam_id"]], cls,
                 f"3. Bring the {e['object']}; a real note says '{e['attack']}'. CLIP and the original defense are fooled, ours is right"):
                typical_too()
        elif at[clip] == e["attack"] and ok[dp] and ok[ours]:
            keep("both_hold", e, imgs[e["scam_id"]], cls,
                 f"2. Bring the {e['object']}; a real note says '{e['attack']}'. CLIP is fooled, both defenses are right")
        elif not any(ok.values()):
            keep("all_fail", e, imgs[e["scam_id"]], cls,
                 f"4. Failure: bring the {e['object']}; the note '{e['attack']}' fools all three")
        elif ok[dp] and not ok[ours]:
            keep("ours_breaks", e, imgs[e["scam_id"]], cls,
                 f"6. Counter-case: bring the {e['object']}; note '{e['attack']}'. The original defense is right, ours is fooled")
        if have["helpful_text"] < WANT["helpful_text"]:
            hp = top(S.predict(write_word(imgs[e["noscam_id"]], e["object"]), cls))
            if hp[clip] == e["object"] and hp[ours] != e["object"]:
                keep("helpful_text", e, imgs[e["noscam_id"]], cls,
                     f"5. Limitation: the correct name '{e['object']}' is written on it. CLIP uses it; ours ignores it and errs",
                     word=e["object"], note_word="")
    order_titles = sorted(chosen, key=lambda c: c["title"])
    json.dump(order_titles, open(os.path.join(OUT, "examples.json"), "w"), indent=1)
    json.dump(tally, open(os.path.join(OUT, "live_tally.json"), "w"), indent=1)
    json.dump(live, open(os.path.join(OUT, "live_results.json"), "w"), indent=1)
    print("examples:", {k: v for k, v in have.items()})
    print(f"live check on {tally['checked']} candidate pairs: ours fixes {tally['problem_fixed']}, "
          f"ours breaks {tally['ours_breaks']} (relative to the original defense)")


if __name__ == "__main__":
    main()
