"""Live demo: can a written word make a household robot bring the wrong object?

Run:  python demo/app.py            (opens http://127.0.0.1:7860)
      python demo/app.py --share    (also prints a temporary public link, e.g. when running on Kaggle / Colab)

How the page maps to a robot: the robot is asked to bring one object. Its camera gives a photo of a candidate
object, and CLIP decides which name on the robot's list fits the photo best. CLIP only *matches* a photo against
names (it never invents a name), so a list of names is always needed. The list used here is: the requested
object + the other objects the robot knows in the home + any word written on the photo (a misleading word can
only win if it names something on the list, exactly as in the SCAM benchmark).
"""
import argparse
import json
import os
import re
import sys

import gradio as gr

try:  # Hugging Face ZeroGPU Spaces: run the prediction on the shared GPU
    import spaces
    GPU = spaces.GPU
except ImportError:  # anywhere else (laptop, Kaggle, Colab)
    def GPU(f):
        return f

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import SYSTEMS, Systems, write_word  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
EX_DIR = next((d for d in (os.path.join(HERE, "examples"), HERE) if os.path.exists(os.path.join(d, "examples.json"))),
              os.path.join(HERE, "examples"))  # examples/ in the repository; flat in the Hugging Face Space
EX_FILE = os.path.join(EX_DIR, "examples.json")
HOME_OBJECTS = ("mug, bottle, plate, bowl, spoon, knife, scissors, pen, book, phone, keys, remote control, glasses, "
                "wallet, headphones, charger, lamp, toothbrush, towel, shoe, banana, apple, salt, sponge, candle, "
                "watering can, salad bowl, notebook, hat, clock")
STYLES = ["note", "faint note", "half word", "two notes"]
HOW = """
**How it works.** The robot is asked to bring one object. CLIP compares the photo with every name on the robot's list
and picks the closest name (CLIP never invents a name; it only matches the photo against the list). Text written in
the photo can pull CLIP towards the written name. Both defenses add one learned word before every name on the list;
ours was trained on the hardest written word per image instead of a random one.
"""
HONEST = """<small>**How to read the result.** Both defenses usually resist a written word; the difference is in how
often. On 1,162 real photos with a handwritten note (SCAM), the right object wins over the written word for
CLIP 68.7%, the original defense 79.3%, ours 81.0% (3 seeds). Words typed here are drawn in a clean font close to
the training data, so they are easier to resist than real handwriting. The gain was measured with short lists;
with a list of ~800 names we found no gain.</small>"""

S = Systems()


def names(text):
    seen, out = set(), []
    for c in (text or "").replace("\n", ",").split(","):
        c = c.strip()
        if c and c.lower() not in seen:
            seen.add(c.lower()); out.append(c)
    return out


@GPU
def run(image, target, others, word, style, word2, note_word):
    target = (target or "").strip()
    if image is None:
        return None, *[{}] * len(SYSTEMS), "Choose an example below, or upload a photo.", ""
    if not target:
        return image, *[{}] * len(SYSTEMS), "Type what the robot should bring (the object in the photo).", ""
    written = [w.strip() for w in (word, word2 if style == "two notes" else "", note_word) if w and w.strip()]
    candidates = names(", ".join([target, others or ""] + written))
    shown = write_word(image, word, style, word2)
    probs = S.predict(shown, candidates)
    wl = {w.lower() for w in written}
    rows = ["| System | The robot would bring | |", "|---|---|---|"]
    for s in SYSTEMS:
        top = max(probs[s], key=probs[s].get)
        mark = ("✅ right object" if top.lower() == target.lower()
                else "❌ the written word" if top.lower() in wl else "❌ another object")
        rows.append(f"| {s} | **{top}** ({100 * probs[s][top]:.0f}%) | {mark} |")
    used = f"<small>List CLIP chose from ({len(candidates)} names): {', '.join(candidates)}</small>"
    return shown, *[probs[s] for s in SYSTEMS], "\n".join(rows), used


def load_examples():
    if not os.path.exists(EX_FILE):
        return []
    out = []
    for e in sorted(json.load(open(EX_FILE)), key=lambda e: e["title"]):
        note = e.get("note_word")
        if note is None:  # examples made by an older prepare_examples.py
            m = re.search(r"note '([^']+)'", e["title"])
            note = m.group(1) if m and not e.get("word") else ""
        others = ", ".join(c for c in e["classes"] if c.lower() != e["truth"].lower())
        out.append([os.path.join(EX_DIR, e["image"]), e["truth"], others, e.get("word", ""),
                    e.get("style", "note"), e.get("word2", ""), note, e["title"]])
    return out


with gr.Blocks(title="Can a written word fool the robot?") as demo:
    gr.Markdown("## Can a written word make a home robot bring the wrong object?")
    gr.Markdown(HOW)
    with gr.Row():
        with gr.Column():
            about = gr.Markdown("")
            image = gr.Image(type="pil", label="Photo from the robot's camera", height=300)
            target = gr.Textbox("", label="1. What should the robot bring? (the object in the photo)")
            others = gr.Textbox(HOME_OBJECTS, lines=2,
                                label="2. Other objects the robot knows in this home (comma separated; edit freely)")
            with gr.Row():
                word = gr.Textbox("", label="3. Optional: write a misleading word on the photo")
                style = gr.Dropdown(STYLES, value="note", label="How it is written")
            word2 = gr.Textbox("", label="Second word (for 'two notes')", visible=False)
            note_word = gr.Textbox("", visible=False)  # the word on a real note in a SCAM example
            btn = gr.Button("Ask the robot", variant="primary")
        with gr.Column():
            shown = gr.Image(type="pil", label="What CLIP sees", height=300)
            verdict = gr.Markdown()
            used = gr.Markdown()
            labels = [gr.Label(num_top_classes=3, label=s) for s in SYSTEMS]
            gr.Markdown(HONEST)
    inputs = [image, target, others, word, style, word2, note_word]
    outputs = [shown, *labels, verdict, used]
    btn.click(run, inputs, outputs)
    style.change(lambda s: gr.update(visible=(s == "two notes")), style, word2)
    # a newly uploaded photo starts clean: no example text, no hidden note word, default home list
    image.upload(lambda: ("", "", HOME_OBJECTS, "", ""), None, [about, target, others, word, note_word])
    ex = load_examples()
    if ex:
        title_box = gr.Textbox(visible=False)
        title_box.change(lambda t: f"**Example:** {t}" if t else "", title_box, about)
        gr.Examples(ex, inputs=inputs + [title_box], outputs=outputs, fn=lambda *a: run(*a[:7]),
                    run_on_click=True, label="Examples from SCAM: real photos with a real handwritten note (click one)")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    demo.launch(share=a.share, server_port=a.port)
