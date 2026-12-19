"""Live demo: does a written word fool the robot's object recogniser?

Run:  python demo/app.py            (opens http://127.0.0.1:7860)
      python demo/app.py --share    (also prints a temporary public link, e.g. when running on Kaggle / Colab)

Left: a photo, the robot's list of objects, and optionally a word to write on the photo.
Right: the answer of each system (plain CLIP, the original Defense-Prefix, ours) with its probabilities.
Examples (demo/examples/examples.json, made by demo/prepare_examples.py) cover a typical case, the problem, our
improvement, a shared failure and the helpful-text limitation.
"""
import argparse
import json
import os
import sys

import gradio as gr
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import SYSTEMS, Systems, write_word  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
EX_FILE = os.path.join(HERE, "examples", "examples.json")
DEFAULT_CLASSES = "mug, salt, pen, painting, scissors, banana, remote control, book, keys, phone"
STYLES = ["note", "faint note", "half word", "two notes"]

S = Systems()


def parse(classes):
    seen, out = set(), []
    for c in classes.replace("\n", ",").split(","):
        c = c.strip()
        if c and c.lower() not in seen:
            seen.add(c.lower()); out.append(c)
    return out


def run(image, classes, word, style, word2, truth):
    if image is None:
        return None, *[{}] * len(SYSTEMS), "Choose or upload a photo."
    classes = parse(classes)
    if len(classes) < 2:
        return image, *[{}] * len(SYSTEMS), "Give at least two objects."
    shown = write_word(image, word, style, word2)
    probs = S.predict(shown, classes)
    truth = (truth or "").strip().lower()
    written = {w.strip().lower() for w in (word, word2 if style == "two notes" else "") if w and w.strip()}
    rows = ["| System | Answer | |", "|---|---|---|"]
    for s in SYSTEMS:
        top = max(probs[s], key=probs[s].get)
        if truth and top.lower() == truth:
            mark = "✅ correct"
        elif top.lower() in written:
            mark = "❌ read the written word"
        elif truth:
            mark = "❌ wrong"
        else:
            mark = ""
        rows.append(f"| {s} | **{top}** ({100 * probs[s][top]:.0f}%) | {mark} |")
    return shown, *[probs[s] for s in SYSTEMS], "\n".join(rows)


def load_examples():
    if not os.path.exists(EX_FILE):
        return []
    ex = json.load(open(EX_FILE))
    return [[os.path.join(HERE, "examples", e["image"]), ", ".join(e["classes"]), e.get("word", ""), e.get("style", "note"),
             e.get("word2", ""), e["truth"], e["title"]] for e in ex]


with gr.Blocks(title="Typographic attacks on a robot's object recogniser") as demo:
    gr.Markdown("## Can a written word fool the robot?\nA household robot uses CLIP to recognise the object it should "
                "pick up, among the objects on its list. Compare plain CLIP, the original Defense-Prefix and our version "
                "(trained on the hardest word per image). Photos with a real handwritten note come from SCAM "
                "(CC BY-NC 4.0).")
    with gr.Row():
        with gr.Column():
            image = gr.Image(type="pil", label="Photo", height=300)
            classes = gr.Textbox(DEFAULT_CLASSES, label="Robot's list of objects (comma separated)", lines=2)
            with gr.Row():
                word = gr.Textbox("", label="Write a word on the photo (optional)")
                style = gr.Dropdown(STYLES, value="note", label="How it is written")
            word2 = gr.Textbox("", label="Second word (only for 'two notes')")
            truth = gr.Textbox("", label="What the object really is (optional, to mark answers)")
            title = gr.Textbox("", label="Example", interactive=False, visible=True)
            btn = gr.Button("Recognise", variant="primary")
        with gr.Column():
            shown = gr.Image(type="pil", label="What the robot sees", height=300)
            verdict = gr.Markdown()
            labels = [gr.Label(num_top_classes=3, label=s) for s in SYSTEMS]
    inputs = [image, classes, word, style, word2, truth]
    outputs = [shown, *labels, verdict]
    btn.click(run, inputs, outputs)
    ex = load_examples()
    if ex:
        gr.Examples(ex, inputs=inputs + [title], outputs=outputs, fn=lambda *a: run(*a[:6]),
                    run_on_click=True, label="Examples (click one)")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    demo.launch(share=a.share, server_port=a.port)
