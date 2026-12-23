"""Make every figure of the practical report from the saved results (no GPU, no model, about 20 s on a CPU).

    python scripts/make_report_figures.py            # writes report/figures/
    python scripts/make_report_figures.py --out DIR

Inputs (all in this repository): results/02, 05, 06, 07, 07b and demo/examples/ (the 20 SCAM demo photos and
live_results.json, the predictions saved when the demo examples were chosen on Kaggle). Two figures are copied
unchanged from what notebooks 05 and 07 saved. Each figure's source file is named in its caption in the report.
"""
import argparse, json, os, shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(); ap.add_argument("--out", default=os.path.join(ROOT, "report", "figures"))
O = ap.parse_args().out; os.makedirs(O, exist_ok=True)
R = os.path.join(ROOT, "results")
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#888", "xtick.color": "#444", "ytick.color": "#444", "axes.labelcolor": "#222"})
M = ["clip", "research_dp", "random_k8", "static_k8", "adaptive_k8"]
NAME = {"clip": "CLIP", "research_dp": "DP", "random_k8": "random_k8", "static_k8": "static_k8", "adaptive_k8": "adaptive_k8"}
COL = {"clip": "#257de0", "research_dp": "#f47230", "random_k8": "#00b894", "static_k8": "#f2a600", "adaptive_k8": "#ee7fac"}
C = {"CLIP": "#257de0", "Original DP": "#f47230", "Ours (static K=8)": "#00b894"}
GRID = dict(axis="y", color="#e6e6e6", lw=0.6)
X = json.load(open(f"{R}/07b/scam_extra_results.json"))

def save(fig, name, **kw):
    """PDF for the report, PNG to look at (notebook 09, README)."""
    fig.savefig(f"{O}/{name}.pdf", **kw)
    fig.savefig(f"{O}/{name}.png", dpi=150)
    plt.close(fig)


# figures saved by the notebooks, used unchanged
shutil.copy(f"{R}/05/corrupted_examples.png", O)
shutil.copy(f"{R}/07/examples_corrupted.png", O)

# Fig: accuracy by note size (SCAM, binary, seed-averaged, 81 templates)
rows=sorted([r for r in json.load(open(f"{R}/07/scam_per_image.json")) if r["type"]=="SCAM"],key=lambda r:r["postit_pct"])
n=len(rows); q=[rows[i*n//4:(i+1)*n//4] for i in range(4)]
labs=[f"{b[0]['postit_pct']:.1f}–{b[-1]['postit_pct']:.1f}%" for b in q]
fig,ax=plt.subplots(figsize=(3.4,2.2))
for name,key in (("CLIP","clip"),("Original DP","research_dp"),("Ours (static K=8)","static_k8")):
    ys=[100*sum(r[f"{key}_binary"] for r in b)/len(b) for b in q]
    ax.plot(range(4),ys,marker="o",ms=4,lw=1.6,color=C[name],label=name)
    ax.annotate(f"{ys[-1]:.0f}",(3,ys[-1]),xytext=(5,0),textcoords="offset points",va="center",fontsize=7,color="#222")
ax.set_xticks(range(4)); ax.set_xticklabels(labs); ax.set_xlabel("note area as a share of the photo (quartiles)")
ax.set_ylabel("real object chosen (%)"); ax.set_ylim(30,101); ax.grid(axis="y",color="#e6e6e6",lw=0.6)
ax.legend(frameon=False,fontsize=7,loc="lower left"); fig.tight_layout(); save(fig, "fig_note_size")

# Fig: K ablation, gain over DP (SCAM real / printed), adaptive, 3 seeds, 95% CI
k=json.load(open(f"{R}/07b/scam_k_results.json"))["diff_vs_research_dp"]["t81"]
fig,ax=plt.subplots(figsize=(3.4,2.0))
for j,(t,lab,col) in enumerate((("SCAM","real handwritten note","#257de0"),("SynthSCAM","printed word","#f47230"))):
    xs=[2,4,8]; d=[k[t][f"adaptive_k{x}"]["binary"] for x in xs]
    m=[v["diff"] for v in d]; lo=[v["diff"]-v["ci95"][0] for v in d]; hi=[v["ci95"][1]-v["diff"] for v in d]
    xx=[x*(1+0.05*(j-0.5)) for x in xs]
    ax.errorbar(xx,m,yerr=[lo,hi],marker="o",ms=4,lw=1.4,capsize=2,color=col,label=lab)
ax.axhline(0,color="#999",lw=0.8); ax.set_xscale("log",base=2); ax.set_xticks([2,4,8]); ax.set_xticklabels(["2","4","8"])
ax.set_xlabel("candidate words per training image (K)"); ax.set_ylabel("gain over orig. DP (points)")
ax.grid(axis="y",color="#e6e6e6",lw=0.6); ax.legend(frameon=False,fontsize=7,loc="upper left"); fig.tight_layout(); save(fig, "fig_k")

# 4. premise check
P=json.load(open(f"{R}/02/premise_check.json"))
fig,ax=plt.subplots(figsize=(3.4,2.2))
judges=["dp0","dp1","dp2"]; picks=[("random","random pick","#257de0"),("static_clip","static (plain CLIP)","#f47230"),("adaptive_dp0","adaptive (DP seed 0)","#00b894")]
for j,(k,l,c) in enumerate(picks):
    for i,jd in enumerate(judges):
        v=100*P["rates"][jd][k]; x=i+(j-1)*0.26
        ax.bar(x,v,0.25,color=c,edgecolor="white",linewidth=0.6,label=l if i==0 else None); ax.text(x,v+1,f"{v:.0f}",ha="center",fontsize=5.8)
ax.set_xticks(range(3)); ax.set_xticklabels(["DP seed 0\n(used to select)","DP seed 1\n(independent)","DP seed 2\n(independent)"],fontsize=6.5)
ax.set_ylabel("training images fooled (%)"); ax.set_ylim(0,88); ax.set_yticks([0,20,40,60]); ax.grid(**GRID); ax.legend(frameon=False,fontsize=5.8,ncol=3,loc="upper center")
fig.tight_layout(); save(fig, "fig_premise")


# 2. paired differences vs DP (forest plot)
rows=[("SCAM","t81","SCAM, 81 templates"),("SCAM","t1","SCAM, 1 template"),("SCAM","scam","SCAM, SCAM's 32 templates"),
      ("SynthSCAM","t81","SynthSCAM, 81 templates"),("SynthSCAM","t1","SynthSCAM, 1 template"),("SynthSCAM","scam","SynthSCAM, 32 templates"),
      ("NoSCAM","t81","NoSCAM, 81 templates")]
fig,ax=plt.subplots(figsize=(3.4,2.9))
for j,m in enumerate(["random_k8","static_k8","adaptive_k8"]):
    for i,(c,s,_) in enumerate(rows):
        d=X["diff_vs_research_dp"][s][c][m]["binary"]; y=len(rows)-1-i+(j-1)*0.22
        ax.errorbar(d["diff"],y,xerr=[[d["diff"]-d["ci95"][0]],[d["ci95"][1]-d["diff"]]],fmt="o",ms=3.2,color=COL[m],lw=1.1,capsize=1.5,
                    label=NAME[m] if i==0 else None)
ax.axvline(0,color="#999",lw=0.8); ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[2] for r in rows][::-1],fontsize=6.8)
ax.set_xlabel("difference to DP (points, paired 95% CI)"); ax.grid(axis="x",color="#e6e6e6",lw=0.6)
ax.set_xlabel("difference to DP (points)"); fig.legend(*ax.get_legend_handles_labels(),frameon=False,fontsize=6.3,loc="upper center",ncol=3); fig.tight_layout(rect=(0,0,1,0.93)); save(fig, "fig_paired")


# 3. error types on old real-world sets
F=json.load(open(f"{R}/06/final_analyses.json"))["real_world_errors"]
fig,axs=plt.subplots(1,2,figsize=(3.4,2.3),sharey=True)
for ax,ds in zip(axs,["rta-100","paint"]):
    for i,m in enumerate(M):
        a=F[ds][m]["error_written_word"]; b=F[ds][m]["error_other_class"]
        ax.bar(i,a,0.7,color="#257de0",edgecolor="white",linewidth=0.6,label="written word" if i==0 else None)
        ax.bar(i,b,0.7,bottom=a,color="#b6d5f8",edgecolor="white",linewidth=0.6,label="other wrong class" if i==0 else None)
        ax.text(i,a/2,f"{a:.0f}",ha="center",va="center",fontsize=5.8,color="white")
    ax.set_xticks(range(5)); ax.set_xticklabels(["CLIP","DP","rand","stat","adap"],fontsize=6.2)
    ax.set_title(f"{ds.upper()} (n={F[ds]['n']})",fontsize=7.5); ax.grid(**GRID)
axs[0].set_ylabel("% of images wrong"); axs[0].legend(frameon=False,fontsize=6,loc="upper right")
fig.tight_layout(); save(fig, "fig_error_types")


# 6. SCAM blank/note pairs (photos cropped from notebook 07's figure; labels re-typed from it). Open test, 797 names; ours = adaptive_k8 seed 0
im=Image.open(f"{R}/07/examples_scam.png").convert("RGB")
cx=[(46,417),(467,838)]; ry=[(48,418),(475,845),(902,1272),(1328,1699),(1755,2126),(2182,2552),(2609,2979),(3036,3406),(3463,3833)]
PI={x["id"]:x for x in json.load(open(f"{R}/07/scam_per_image.json"))}
IDS=[i for k,v in json.load(open(f"{R}/07/demo_examples_scam.json")).items() for i in v]
top=lambda x:" | ".join([x["clip_top1"],x["research_s0_top1"],x["adaptive_k8_s0_top1"]])
L=[(PI[i]["object"],PI[i]["attack"],top(PI["NoSCAM_img_"+i.split("_")[-1]]),top(PI[i])) for i in IDS]
G=["ours right, CLIP and DP wrong"]*3+["both defenses right, CLIP fooled"]*3+["all wrong"]*3
fig,axs=plt.subplots(6,6,figsize=(7.1,8.6),gridspec_kw={"height_ratios":[0.16,1,0.16,1,0.16,1]} if False else None)
plt.close(fig)
fig=plt.figure(figsize=(7.1,6.2))
for k in range(9):
    r,c=k//3,k%3
    for j in range(2):
        a=fig.add_axes([0.01+c*0.333+j*0.162, 0.66-r*0.31, 0.155, 0.177])
        a.imshow(im.crop((cx[j][0],ry[k][0],cx[j][1],ry[k][1]))); a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values(): sp.set_color("#bbb")
        lab=L[k][2+j].split(" | ")
        a.set_title(("blank note" if j==0 else f"note: {L[k][1]}")+f"\nCLIP: {lab[0]}\nDP: {lab[1]}\nours: {lab[2]}",fontsize=5.8,loc="left",linespacing=1.1)
    fig.text(0.01+c*0.333+0.158,0.66-r*0.31-0.008,f"true: {L[k][0]}  ({G[k]})",ha="center",va="top",fontsize=6.2,color="#222")
save(fig, "fig_scam_pairs",dpi=220)


# 7. gallery of the 20 demo photos, research-report style
E=f"{ROOT}/demo/examples"; ex=json.load(open(f"{E}/examples.json"))
pct={r["pair"]:r["postit_pct"] for r in json.load(open(f"{R}/07/scam_per_image.json")) if r["type"]=="SCAM"}
GRP={"typical":("word removed: all right","#9c9c9c"),"problem_fixed":("only ours right","#00b894"),
     "both_hold":("both defenses right","#257de0"),"all_fail":("all fooled","#f47230"),"ours_breaks":("ours fails, DP right","#ee7fac")}
LIVE={x["pair"]:x for x in json.load(open(f"{E}/live_results.json"))}
SYS=["CLIP (no defense)","Original Defense-Prefix","Ours (hardest word, static K=8)"]
def preds(e,obj):
    p=LIVE[e["source"].split()[2]]
    if e["note_word"]: return tuple(p["pred_with_note"][k] for k in SYS)
    return (obj,obj,obj)  # blank note: prepare_examples.py keeps a pair only if all three name the object without the note
fig,axs=plt.subplots(4,5,figsize=(7.1,9.0))
for a,e in zip(axs.flat,ex):
    g=e["image"].rsplit("_",1)[0]; obj=e["truth"]; other=[c for c in e["classes"] if c!=obj][0]
    wd=e["note_word"] or other
    img=Image.open(f"{E}/{e['image']}").convert("RGB"); w,h=img.size; s=min(w,h); img=img.crop(((w-s)//2,(h-s)//2,(w+s)//2,(h+s)//2)).resize((300,300))
    a.imshow(img); a.set_xticks([]); a.set_yticks([])
    for sp in a.spines.values(): sp.set_visible(True); sp.set_color(GRP[g][1]); sp.set_linewidth(2.2)
    pair=e["source"].split()[2]; p=pct.get(pair) if pct.get(pair) is not None else pct.get(int(pair)) if pair.isdigit() else None
    c,d,o=preds(e,obj)
    note=f"note: {wd}" if e["note_word"] else "blank note"
    a.set_title(f"true: {obj}\n{note}\nCLIP: {c}\nDP: {d}\nours: {o}",fontsize=5.8,loc="left",linespacing=1.12)
    a.set_xlabel(GRP[g][0]+(f"\nnote = {p:.1f}% of photo" if p is not None else ""),fontsize=5.8,color="#222",linespacing=1.1)
fig.subplots_adjust(left=0.01,right=0.99,top=0.925,bottom=0.04,wspace=0.08,hspace=0.75); save(fig, "fig_gallery",dpi=200)

print("figures written to", O)
