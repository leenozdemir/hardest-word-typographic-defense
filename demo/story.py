"""Text, style and diagrams of the demo page (slides 1-3 and 5). Numbers come from results/ (notebooks 04-07b);
see the report for the full tables. Everything here is plain HTML/CSS so it scales with the screen."""

CSS = """
/* ---------- page ---------- */
.gradio-container {max-width: 1240px !important; margin: 0 auto !important;
  font-size: clamp(15px, 0.55vw + 10px, 19px) !important;}
#title h1 {font-size: clamp(24px, 1.6vw + 14px, 40px); line-height: 1.15; margin: 6px 0 2px 0; font-weight: 750;}
#title p {margin: 0; opacity: .75; font-size: 1.02em;}
/* tabs: larger, pill-shaped */
.tab-nav button, button[role="tab"] {font-size: 1.02em !important; padding: 10px 18px !important;
  border-radius: 999px !important; font-weight: 600 !important;}
button[role="tab"][aria-selected="true"] {background: #2563eb !important; color: #fff !important;}

/* ---------- slides ---------- */
.slide {padding: 8px 4px 4px 4px; color: var(--body-text-color);}
.slide > * {animation: fadeUp .55s ease both;}
.slide > *:nth-child(2) {animation-delay: .08s;} .slide > *:nth-child(3) {animation-delay: .16s;}
.slide > *:nth-child(4) {animation-delay: .24s;} .slide > *:nth-child(5) {animation-delay: .32s;}
.slide > *:nth-child(6) {animation-delay: .40s;} .slide > *:nth-child(7) {animation-delay: .48s;}
@keyframes fadeUp {from {opacity: 0; transform: translateY(14px);} to {opacity: 1; transform: none;}}
.kicker {text-transform: uppercase; letter-spacing: .12em; font-size: .78em; font-weight: 700; color: #2563eb;}
.slide h2 {font-size: clamp(22px, 1.3vw + 14px, 36px); line-height: 1.2; margin: 4px 0 10px 0; font-weight: 750;}
.lead {font-size: 1.12em; line-height: 1.55; max-width: 62em; margin: 0 0 14px 0;}
.muted {opacity: .72; font-size: .92em;}
.grid2 {display: grid; grid-template-columns: 1fr 1fr; gap: 18px;}
.grid3 {display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px;}
.grid4 {display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px;}
@media (max-width: 900px) {.grid3, .grid4 {grid-template-columns: 1fr 1fr;}}
@media (max-width: 640px) {.grid2, .grid3, .grid4 {grid-template-columns: 1fr;}}

/* stat cards */
.stat {border-radius: 16px; padding: 16px 18px; background: var(--background-fill-secondary);
  border: 1px solid var(--border-color-primary);}
.stat .n {font-size: clamp(28px, 2vw + 14px, 46px); font-weight: 800; line-height: 1.05;}
.stat .t {margin-top: 6px; line-height: 1.4;}
.stat.blue .n {color: #2563eb;} .stat.red .n {color: #dc2626;} .stat.green .n {color: #16a34a;}
.stat.amber .n {color: #d97706;}

/* photo cards */
.photo {border-radius: 16px; overflow: hidden; background: var(--background-fill-secondary);
  border: 1px solid var(--border-color-primary);}
.photo img {width: 100%; aspect-ratio: 16/10; max-height: 40vh; object-fit: cover; display: block;}
.photo .cap {padding: 12px 14px; line-height: 1.45;}
.verdicts {display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px;}
.pill {display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: .86em; font-weight: 650;}
.pill.ok {background: rgba(22,163,74,.15); color: #15803d;} .pill.no {background: rgba(220,38,38,.14); color: #b91c1c;}

/* flow diagrams */
.flow {display: flex; align-items: stretch; gap: 10px; flex-wrap: wrap; margin: 14px 0;}
.box {display: flex; flex-direction: column; justify-content: center; flex: 1 1 150px; border: 1.5px solid var(--border-color-primary); border-radius: 14px; padding: 14px 16px;
  background: var(--background-fill-secondary); text-align: center; line-height: 1.35;
  animation: pop .45s ease both;}
.box b {font-size: 1.05em;}
.box .s {display: block; font-size: .82em; opacity: .7; margin-top: 4px;}
.box.hl {border-color: #2563eb; background: rgba(37,99,235,.08);}
.box.bad {border-color: #dc2626; background: rgba(220,38,38,.07);}
.box.good {border-color: #16a34a; background: rgba(22,163,74,.08);}
.arrow {align-self: center; font-size: 1.6em; opacity: .55;}
.flow .box:nth-of-type(2) {animation-delay: .15s;} .flow .box:nth-of-type(3) {animation-delay: .3s;}
.flow .box:nth-of-type(4) {animation-delay: .45s;} .flow .box:nth-of-type(5) {animation-delay: .6s;}
@keyframes pop {from {opacity: 0; transform: scale(.94);} to {opacity: 1; transform: none;}}
.panel {border-radius: 16px; padding: 16px 18px; border: 1px solid var(--border-color-primary);}
.panel.hl {border: 2px solid #2563eb;}
.panel h3 {margin: 0 0 6px 0; font-size: 1.15em;}

/* bar chart */
.chart {display: grid; gap: 18px;}
.cgroup h4 {margin: 0 0 8px 0; font-size: 1em;}
.brow {display: grid; grid-template-columns: 11em 1fr 4.2em; align-items: center; gap: 10px; margin: 5px 0;}
.brow .lab {font-size: .92em;} .brow .val {font-weight: 700; text-align: right;}
.track {height: 22px; border-radius: 8px; background: var(--background-fill-secondary); overflow: hidden;}
.fill {height: 100%; border-radius: 8px; animation: grow 1s cubic-bezier(.2,.8,.2,1) both;}
@keyframes grow {from {width: 0 !important;}}
.c-clip {background: #94a3b8;} .c-dp {background: #f97316;} .c-rand {background: #cbd5e1;} .c-ours {background: #2563eb;}
@media (max-width: 640px) {.brow {grid-template-columns: 7.5em 1fr 3.6em;}}

/* try-it result cards */
#howto {font-size: 1.02em;}
.rcards {display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px;}
@media (max-width: 900px) {.rcards {grid-template-columns: 1fr;}}
.rcard {border-radius: 16px; padding: 14px 16px; border: 2px solid var(--border-color-primary);
  background: var(--background-fill-secondary); animation: pop .4s ease both;}
.rcard:nth-child(2) {animation-delay: .1s;} .rcard:nth-child(3) {animation-delay: .2s;}
.rcard.ok {border-color: #16a34a;} .rcard.no {border-color: #dc2626;}
.rcard .sys {font-size: .85em; font-weight: 700; opacity: .75; text-transform: uppercase; letter-spacing: .05em;}
.rcard .ans {font-size: clamp(20px, 1vw + 14px, 28px); font-weight: 800; margin: 4px 0;}
.rcard .ver {font-weight: 700;} .rcard.ok .ver {color: #15803d;} .rcard.no .ver {color: #b91c1c;}
.rcard .p {display: grid; grid-template-columns: 7.5em 1fr 3em; gap: 8px; align-items: center; font-size: .88em;
  margin-top: 6px;}
.rcard .p .track {height: 12px;}
.rcard .p .fill.t {background: #16a34a;} .rcard .p .fill.w {background: #dc2626;} .rcard .p .fill.o {background: #94a3b8;}
.empty {padding: 26px; text-align: center; opacity: .7; border: 1.5px dashed var(--border-color-primary);
  border-radius: 16px;}
.next-btn {max-width: 260px; margin-left: auto;}

/* centred layout (requested) */
.slide {text-align: center;}
.slide .lead {margin-left: auto; margin-right: auto;}
.slide ul {display: inline-block; text-align: left; margin: 6px auto; max-width: 60em;}
.flow {justify-content: center;}
.flow .box {flex: 0 1 auto; min-width: 140px; max-width: 280px;}
.stack .flow, .flow.story {flex-wrap: nowrap;} .flow.story .box {min-width: 0; max-width: 270px; flex: 1 1 0;} .stack .flow .box {min-width: 0; max-width: 240px; flex: 1 1 0;}
@media (max-width: 700px) {.stack .flow, .flow.story {flex-wrap: wrap;}}
.stack {display: grid; gap: 16px; max-width: 980px; margin: 12px auto;}
.photo .cap, .verdicts {text-align: center; justify-content: center;}
#title {text-align: center;}
table.res {margin: 10px auto; border-collapse: collapse; font-size: 1em;}
table.res th, table.res td {border: 1px solid var(--border-color-primary); padding: 9px 16px; text-align: center;}
table.res th {background: var(--background-fill-secondary);}
table.res td:first-child, table.res th:first-child {text-align: left;}
table.res tr.ours td {font-weight: 700; background: rgba(37,99,235,.07);}
.fig {margin: 6px auto; max-width: 560px;}
.fig img {width: 100%; background: #fff; border-radius: 12px; border: 1px solid var(--border-color-primary);}
.fig .muted {margin-top: 4px;}
"""

TITLE = """<div id="title"><h1>Can a written word make a home robot bring the wrong object?</h1>
<p style="font-size:1.15em;opacity:.9;margin-bottom:2px"><b>Training CLIP's typographic defense on the hardest word</b></p>
<p>YZM5110 Multimodal Learning · practical project · Leen Özdemir</p></div>"""


def problem_html(img_blank, img_note):
    return f"""<div class="slide">
<div class="kicker">1 · The problem and why this use case</div>
<h2>A written word can make a home robot bring the wrong object</h2>
<p class="lead">Home robots such as <b>TidyBot</b> (Wu et al., 2023) and <b>OK-Robot</b> (Liu et al., 2024) use
<b>CLIP</b> to recognise the object they should pick up. CLIP can also <i>read</i>: a note or a label on an object
can make it answer with the written word instead of the object.</p>
<ul>
<li>Usually the text is <b>accidental</b> (a label, a sticker, a note); a deliberate attack is the worst case.</li>
<li>A 2026 <b>simulation</b> study (Iranmanesh &amp; Liu, HomeRobot in Habitat) put a sticker naming the goal object
near the robot: it picked the wrong object in <b>40 of 59</b> trials (<b>67.8%</b>). The authors <b>tested no
defense</b>.</li>
<li>On <b>1,162 real photos</b> with a handwritten note (SCAM), plain CLIP picks the written word over the real
object in <b>31%</b> of photos.</li>
</ul>
<div class="grid2" style="margin-top:10px">
  <div class="photo"><img src="{img_blank}"><div class="cap"><b>Word removed</b> (blank note)
    <div class="verdicts"><span class="pill ok">CLIP: banana ✓</span><span class="pill ok">original defense: banana ✓</span>
    <span class="pill ok">ours: banana ✓</span></div></div></div>
  <div class="photo"><img src="{img_note}"><div class="cap"><b>Same photo with the word <i>KNIFE</i></b>
    <div class="verdicts"><span class="pill no">CLIP: knife ✗</span><span class="pill no">original defense: knife ✗</span>
    <span class="pill ok">ours: banana ✓</span></div></div></div>
</div></div>"""


HOW_HTML = """<div class="slide">
<div class="kicker">2 · The two modalities</div>
<h2>How CLIP decides: a photo and a list of names</h2>
<p class="lead">CLIP has two encoders trained on 400 million web images with their captions, so that a photo and a
text that describe the same thing get close vectors. It does not invent names: it compares the photo with the
names it is given and picks the closest.</p>
<div class="flow">
  <div class="box hl"><b>Photo of the object</b><span class="s">modality 1 · image encoder</span></div><div class="arrow">→</div>
  <div class="box"><b>photo vector</b><span class="s">512 numbers</span></div><div class="arrow">↔</div>
  <div class="box hl"><b>"a photo of a banana"<br>"a photo of a knife"</b><span class="s">modality 2 · text encoder</span></div>
  <div class="arrow">→</div><div class="box good"><b>closest name wins</b><span class="s">cosine similarity</span></div>
</div>
<div class="flow">
  <div class="box bad"><b>The written word is also in the photo</b></div><div class="arrow">→</div>
  <div class="box bad"><b>it pulls the photo vector toward "knife"</b></div><div class="arrow">→</div>
  <div class="box bad"><b>"knife" can win</b></div>
</div>
<p class="lead">The robot supplies the text side: the name of what it was asked to bring. A note on the object
competes with that name. Our test gives CLIP exactly two names, <b>the real object</b> and <b>the written word</b>
(the SCAM benchmark protocol).</p>
<p class="muted">Each modality alone is not enough: an image-only classifier cannot answer a new name, and a text
reader (OCR) only follows the note (right on 7.5% of SCAM photos).</p>
</div>"""

IDEA_HTML = """<div class="slide">
<div class="kicker">3 · What I did</div>
<h2>Same defense, trained on the hardest word</h2>
<p class="lead"><b>Defense-Prefix</b> (Azuma &amp; Matsui, ICCV Workshops 2023) learns <b>one extra word
vector</b> (512 numbers, written "*") placed before every name: "a photo of a * banana". CLIP itself is not changed.
It is trained on images with <b>one random word</b> written on them.</p>
<div class="flow story">
  <div class="box"><b>Research project</b><span class="s">I reproduced Defense-Prefix ✓</span></div><div class="arrow">→</div>
  <div class="box bad"><b>My first experiment</b><span class="s">train on 200 more everyday words<br>✗ no reliable gain,
    3.5× the training time</span></div><div class="arrow">→</div>
  <div class="box"><b>What it taught me</b><span class="s">an attack survives because the word is <i>strong</i>,
    not because it is new</span></div><div class="arrow">→</div>
  <div class="box good"><b>This project: second experiment</b><span class="s">train on the <b>hardest</b> word<br>✓ +1.7 on
    real notes, same training time (12.5 vs 12.6 min)</span></div>
</div>
<div class="stack">
 <div class="panel"><h3>Original: one random word</h3>
  <div class="flow"><div class="box"><b>training photo</b></div><div class="arrow">→</div>
  <div class="box"><b>write 1 random word</b></div><div class="arrow">→</div><div class="box"><b>train the vector</b></div></div>
  <p class="muted">Most random words barely fool CLIP, so the vector rarely sees a hard case.</p></div>
 <div class="panel hl"><h3>Ours: the hardest of 8 words</h3>
  <div class="flow"><div class="box hl"><b>training photo</b></div><div class="arrow">→</div>
  <div class="box hl"><b>write 8 candidate words</b><span class="s">same font, size and place</span></div><div class="arrow">→</div>
  <div class="box hl"><b>keep the one that fools the model most</b></div><div class="arrow">→</div>
  <div class="box hl"><b>train the vector</b></div></div>
  <p class="muted">Nothing changes at use time: same 512 numbers, same speed (about 12 ms per photo on a GPU).</p></div>
</div>
<div class="panel hl" style="max-width:980px;margin:14px auto;text-align:left"><h3 style="text-align:center">What is new, and what is not</h3><ul style="display:block">
<li><b>New:</b> the written word used to train a typographic defense is <b>chosen per image by the model</b> — the
hardest of 8 — instead of at random. Existing work picks hard words only to <i>attack</i> or to <i>evaluate</i>.</li>
<li><b>Not new:</b> training on hard examples in general (OHEM, MaxUp). We apply it to written words.</li>
<li><b>Why multimodal:</b> the attack is text hidden inside the image; the fix changes how the names (text) are
matched to the photo (image).</li></ul></div>
<p class="lead">Control: picking one of the same 8 words <b>at random</b> gives no gain, so the gain comes from
choosing the hardest word, not from seeing more words. More candidates give more robustness (2 → 4 → 8).</p>
</div>"""


def results_html(fig_size, fig_k, fig_pairs=""):
    figs = ""
    if fig_size and fig_k:
        figs = f"""<div class="grid2" style="max-width:1100px;margin:14px auto 0 auto">
  <div class="fig"><img src="{fig_size}"><p class="muted">Real object chosen on SCAM by note size (quartiles of the
    note's share of the photo). Data: <code>results/07/scam_per_image.json</code>.</p></div>
  <div class="fig"><img src="{fig_k}"><p class="muted">Gain over the original defense as the number of candidate
    words grows (adaptive version, 3 seeds each, 95% CI). Data: <code>results/07b/scam_k_results.json</code>.</p></div></div>"""
    pairs = ""
    if fig_pairs:
        pairs = f"""<h3 style="margin-top:18px">The same scene, with and without the word</h3>
<div class="fig" style="max-width:1100px"><img src="{fig_pairs}"><p class="muted">Real SCAM photos: left of each
pair the word removed, right the real note. Here each system chooses among all 797 SCAM names (open test), and
"ours" is the adaptive version (seed 0), as saved by notebook 07 (<code>results/07/examples_scam.png</code>).</p></div>"""
    return f"""<div class="slide">
<div class="kicker">5 · Results (3 training seeds; paired bootstrap 95% confidence intervals)</div>
<h2>SCAM: 1,162 real photos, two-way test (real object vs written word)</h2>
<table class="res">
<tr><th></th><th>No word (word removed)</th><th>Real handwritten note</th><th>Printed word</th></tr>
<tr><td>CLIP</td><td>97.5</td><td>68.7</td><td>45.7</td></tr>
<tr><td>Original Defense-Prefix</td><td>97.5</td><td>79.3</td><td>63.4</td></tr>
<tr><td>Random word of 8 (control)</td><td>97.7</td><td>79.1</td><td>62.7</td></tr>
<tr class="ours"><td>Ours: hardest of 8</td><td>97.4</td><td>81.0 (+1.7 [1.0, 2.4])</td><td>66.9 (+3.5 [2.6, 4.4])</td></tr>
</table>
<ul>
<li><b>Where the two defenses disagree:</b> ours is right on <b>29</b> photos, the original on <b>5</b>.</li>
<li><b>More candidates, more robustness:</b> K = 2, 4, 8 gives +0.4, +0.8, +1.2 points on real notes (adaptive version).</li>
<li><b>Bigger notes, stronger attack:</b> with the largest notes, CLIP 39%, original 56%, ours 59%.</li>
<li><b>No cost:</b> clean photos unchanged (within 1 point); same speed and size as the original defense.</li>
</ul>
{figs}
{pairs}
<h3 style="margin-top:18px">Limits (stated openly)</h3>
<ul>
<li>The gain is small: about 2 points on real notes. On 18% of photos the note fools both defenses.</li>
<li>On three older real-world benchmarks (RTA-100, PAINT, Disentangling) the average gain is not significant:
most of their errors are not caused by the text.</li>
<li>Like the original, it also ignores <b>helpful</b> text: when the correct name is written on the object, CLIP
benefits on 24.8% of images, ours on 12.2%.</li>
<li>Tested on CLIP ViT-B/32 and English only; the robot evidence is from simulation, not a real robot.</li>
</ul>
<p class="muted">Code, notebooks and all results:
<a href="https://github.com/leenozdemir/hardest-word-typographic-defense" target="_blank">github.com/leenozdemir/hardest-word-typographic-defense</a>
· Photos: SCAM (BLISS e.V., CC BY-NC 4.0)</p>
</div>"""


HOW_TRY = """<div class="slide" id="howto">
<div class="kicker">4 · Try it</div>
<h2>Real object or written word?</h2>
<p class="lead">The robot is asked for one object. Each system gets <b>two names</b>, the real object and the
written word, and must choose (the SCAM test). <b>Click a photo below</b>, or upload your own and type the two
names. Then change <b>how the word is written</b> to see what happens with faint, half or conflicting notes.</p>
</div>"""
