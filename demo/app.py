"""Live demo: is this really the object the robot was asked for, or is that only what is written on it?

Run:  python demo/app.py            (opens http://127.0.0.1:7860)
      python demo/app.py --share    (also prints a temporary public link, e.g. when running on Kaggle / Colab)

The page has five tabs (problem, modalities, method, live test, results). The live test is the two-way test of
the SCAM benchmark, the main result of the project: each system is given exactly two names, the real object and
the word written on it, and must say which one the photo shows. CLIP never invents a name (it only scores how well
the photo matches each name it is given), so the two names are always provided.
"""
import argparse
import base64
import io
import json
import os
import re
import sys

import gradio as gr
from PIL import Image

try:  # Hugging Face ZeroGPU Spaces: run the prediction on the shared GPU
    import spaces
    GPU = spaces.GPU
except ImportError:  # anywhere else (laptop, Kaggle, Colab)
    def GPU(f):
        return f

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import SYSTEMS, Systems, write_word  # noqa: E402
import story  # noqa: E402  (text, style and diagrams of the tabs)

HERE = os.path.dirname(os.path.abspath(__file__))
EX_DIR = next((d for d in (os.path.join(HERE, "examples"), HERE) if os.path.exists(os.path.join(d, "examples.json"))),
              os.path.join(HERE, "examples"))  # examples/ in the repository and the Space; flat in older Spaces
EX_FILE = os.path.join(EX_DIR, "examples.json")
STYLES = ["note", "faint note", "half word", "two notes"]
HOW = """
**How it works.** A home robot asked to bring the *mug* must decide: is this object really a mug, or does it only
have "mug" (or another name) written on it? CLIP does not invent names: it scores how well the photo matches each
name it is given. So we give it exactly two names, **the real object** and **the written word**, and see which one
wins. This is the two-way test of the SCAM benchmark, our main result. Both defenses add one learned word before
each name; ours was trained on the hardest written word per image instead of a random one.
"""
HONEST_MD = """<small>**How to read the result.** Both defenses usually resist a written word; the difference is in how
often. In the same two-way test on 1,162 real photos with a handwritten note (SCAM), the real object wins for
CLIP 68.7%, the original defense 79.3%, ours 81.0% (3 seeds). Where the two defenses disagree, ours is right on
29 photos and the original on 5; on 214 photos (18%) the note fools both, mostly large notes. The examples below
were picked to show every case, so they do not reflect these proportions. Words typed here are drawn in a clean
font close to the training data, so they are easier to resist than real handwriting.</small>"""


S = Systems()


def b64(path, width=900):
    """Data URI of a photo, so the slides need no file server."""
    if not os.path.exists(path):
        return ""
    im = Image.open(path).convert("RGB")
    if im.width > width:
        im = im.resize((width, round(im.height * width / im.width)))
    buf = io.BytesIO()
    im.save(buf, "PNG" if path.endswith(".png") else "JPEG", **({} if path.endswith(".png") else {"quality": 85}))
    return f"data:image/{'png' if path.endswith('.png') else 'jpeg'};base64," + base64.b64encode(buf.getvalue()).decode()


@GPU
def run(image, target, word, style, word2, already_written, competitor=""):
    """Two-way test: the real object vs the written word(s). Typed words are drawn on the photo; the word on a real
    SCAM note (already_written) is already in the photo and is not drawn again."""
    target, word, word2 = (target or "").strip(), (word or "").strip(), (word2 or "").strip()
    empty = (None if image is None else image), *[{}] * len(SYSTEMS)
    if image is None:
        return *empty, "Click an example below, or upload a photo."
    if not target or not word:
        return *empty, "Fill in both names: what the object really is, and the word written on it."
    written = [word] + ([word2] if style == "two notes" and word2 else [])
    # helpful-text case: the real name itself is written; it then competes with another name (competitor)
    candidates = []
    for n in [target] + written + ([competitor.strip()] if competitor and competitor.strip() else []):
        if n.lower() not in {c.lower() for c in candidates}:
            candidates.append(n)
    if len(candidates) < 2:
        return *empty, "The written word is the real name: give a different word to test the attack."
    shown = image if already_written else write_word(image, word, style, word2)
    probs = S.predict(shown, candidates)
    rows = ["| System | Says the photo is | |", "|---|---|---|"]
    for s in SYSTEMS:
        top = max(probs[s], key=probs[s].get)
        mark = ("✅ the real object" if top.lower() == target.lower()
                else "❌ fooled by the written word" if top.lower() in {w.lower() for w in written} else "❌ wrong")
        rows.append(f"| {s} | **{top}** ({100 * probs[s][top]:.0f}%) | {mark} |")
    return shown, *[probs[s] for s in SYSTEMS], "\n".join(rows)


def load_examples():
    """[{image, target, word, already, competitor, title}] from examples.json, in file order."""
    if not os.path.exists(EX_FILE):
        return []
    out = []
    for e in json.load(open(EX_FILE)):
        note = e.get("note_word")
        if note is None:  # examples made by an older prepare_examples.py
            m = re.search(r"note '([^']+)'", e["title"])
            note = m.group(1) if m and not e.get("word") else ""
        typed = e.get("word", "")
        other = next((c for c in e["classes"] if c.lower() != e["truth"].lower()), "")
        helpful = typed and typed.lower() == e["truth"].lower()
        out.append({"image": os.path.join(EX_DIR, e["image"]), "target": e["truth"],
                    # real note: its word, already in the photo; blank note: the pair's other name, nothing drawn
                    "word": note or typed or other, "already": bool(note) or not typed,
                    "competitor": other if helpful else "", "title": e["title"],
                    "short": f'{e["truth"]} · {note.upper()}' if note else f'{e["truth"]} · blank note'})
    return out


EXAMPLES = load_examples()


def pick(evt: gr.SelectData):
    """Clicking a photo in the gallery fills the inputs and runs the test at once."""
    e = EXAMPLES[evt.index]
    img = Image.open(e["image"]).convert("RGB")
    fields = [img, e["target"], e["word"], "note", "", e["already"], e["competitor"]]
    return [*fields, f"**Example:** {e['title']}", *run(*fields)]


with gr.Blocks(title="Can a written word make a home robot bring the wrong object?") as demo:
    gr.HTML(f"<style>{story.CSS}</style>{story.TITLE}")
    with gr.Tabs() as tabs:
        with gr.Tab("1 · The problem", id=0):
            gr.HTML(story.problem_html(b64(os.path.join(EX_DIR, "typical_0.jpg")),
                                       b64(os.path.join(EX_DIR, "problem_fixed_0.jpg"))))
            n1 = gr.Button("Next: how CLIP decides →", elem_classes="next-btn")
        with gr.Tab("2 · Two modalities", id=1):
            gr.HTML(story.HOW_HTML)
            n2 = gr.Button("Next: what I did →", elem_classes="next-btn")
        with gr.Tab("3 · What I did", id=2):
            gr.HTML(story.IDEA_HTML)
            n3 = gr.Button("Next: try it live →", elem_classes="next-btn")
        with gr.Tab("4 · Try it", id=3):
            gr.Markdown(HOW)
            with gr.Row():
                with gr.Column():
                    about = gr.Markdown("")
                    image = gr.Image(type="pil", label="Photo from the robot's camera", height=300)
                    target = gr.Textbox("", label="1. What is the object really? (what the robot should bring, e.g. mug)")
                    with gr.Row():
                        word = gr.Textbox("", label="2. The word written on it (e.g. salt)")
                        style = gr.Dropdown(STYLES, value="note", label="How a typed word is drawn")
                    word2 = gr.Textbox("", label="Second word (for 'two notes')", visible=False)
                    already = gr.Checkbox(False, label="The word is already on the photo (real note), do not draw it")
                    competitor = gr.Textbox("", visible=False)  # used only by the helpful-text example
                    btn = gr.Button("Ask the robot", variant="primary")
                with gr.Column():
                    shown = gr.Image(type="pil", label="What CLIP sees", height=300)
                    verdict = gr.Markdown()
                    labels = [gr.Label(num_top_classes=3, label=s) for s in SYSTEMS]
                    gr.Markdown(HONEST_MD)
            if EXAMPLES:
                gr.Markdown("### Examples from SCAM: real photos with a real handwritten note (click a photo)")
                gallery = gr.Gallery(value=[(e["image"], e["title"]) for e in EXAMPLES], columns=5, height="auto",
                                     allow_preview=False, show_label=False)
            n4 = gr.Button("Next: results →", elem_classes="next-btn")
            inputs = [image, target, word, style, word2, already, competitor]
            outputs = [shown, *labels, verdict]
            btn.click(run, inputs, outputs)
            style.change(lambda s: gr.update(visible=(s == "two notes")), style, word2)
            # a newly uploaded photo starts clean
            image.upload(lambda: ("", "", "", False, ""), None, [about, target, word, already, competitor])
            if EXAMPLES:
                gallery.select(pick, None, inputs + [about] + outputs)
        with gr.Tab("5 · Results", id=4):
            FIG = next((d for d in (os.path.join(HERE, "figures"), os.path.join(os.path.dirname(HERE), "figures"))
                        if os.path.exists(os.path.join(d, "fig_note_size.png"))), "")
            gr.HTML(story.results_html(b64(os.path.join(FIG, "fig_note_size.png"), 1100) if FIG else "",
                                       b64(os.path.join(FIG, "fig_k.png"), 1100) if FIG else "",
                                       b64(os.path.join(FIG, "fig_scam_pairs.png"), 1400) if FIG else ""))
    for b, k in ((n1, 1), (n2, 2), (n3, 3), (n4, 4)):
        b.click(lambda k=k: gr.Tabs(selected=k), None, tabs)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    demo.launch(share=a.share, server_port=a.port)
