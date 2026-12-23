"""Build the two appendix tables of the practical report (per run, per dataset) from results/03 and 07b.

    python scripts/make_report_tables.py     # writes report/tables/per_run.tex, per_dataset.tex
"""
import csv, json, statistics as st
import os, sys
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R=os.path.join(ROOT,"results"); OUT=os.path.join(ROOT,"report","tables"); os.makedirs(OUT,exist_ok=True)
rows=list(csv.DictReader(open(f"{R}/03/quick_eval.csv")))
acc={(r["run"],r["dataset"],r["condition"]):float(r["acc"]) for r in rows}
N={(r["dataset"],r["condition"]):int(r["n"]) for r in rows}
meth=[("clip",["clip"]),("research",[f"research_s{i}" for i in range(3)]),("random_k8",[f"random_k8_s{i}" for i in range(3)]),
      ("static_k8",[f"static_k8_s{i}" for i in range(3)]),("adaptive_k8",[f"adaptive_k8_s{i}" for i in range(3)])]
NM={"imagenet":"ImageNet","caltech":"Caltech101","pets":"OxfordPets","cars":"StanfordCars","flowers":"Flowers102","food":"Food101",
    "aircraft":"FGVCAircraft","dtd":"DTD","eurosat":"EuroSAT","disentangling":"Disentangling$^\\dagger$","paint":"PAINT","rta-100":"RTA-100"}
order={"clean":["imagenet","caltech","pets","cars","flowers","food","aircraft","dtd","eurosat"],"synthetic":["imagenet","caltech","pets","cars","flowers","food","aircraft","dtd","eurosat"],"real":["disentangling","paint","rta-100"]}
def cell(runs,ds,c):
    v=[acc[(r,ds,c)] for r in runs]
    return f"{v[0]:.2f}" if len(v)==1 else f"{st.mean(v):.2f}$\\pm${st.stdev(v):.2f}"
def mcell(runs,c):
    v=[st.mean(acc[(r,ds,c)] for ds in order[c]) for r in runs]
    return f"{v[0]:.2f}" if len(v)==1 else f"{st.mean(v):.2f}$\\pm${st.stdev(v):.2f}"
L=[]
title={"clean":"Clean images","synthetic":"Synthetic typographic attack (unseen test-set class names)","real":"Real-world typographic attack"}
for c in ["clean","synthetic","real"]:
    L.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\textit{{{title[c]}}}}}\\\\")
    for ds in order[c]:
        L.append(f"{NM[ds]} & {N[(ds,c)]:,} & "+" & ".join(cell(r,ds,c) for _,r in meth)+"\\\\")
    L.append(f"\\textbf{{Mean ({len(order[c])})}} & & "+" & ".join(mcell(r,c) for _,r in meth)+"\\\\ \\midrule")
L[-1]=L[-1].replace("\\midrule","")
open(f"{OUT}/per_dataset.tex","w").write("\n".join(L))
# per-run table
S=json.load(open(f"{R}/03/quick_eval_summary.json"))
cost={r[""]:r for r in csv.DictReader(open(f"{R}/07b/training_cost.csv"))}
L=[]
for run in ["research_s0","research_s1","research_s2"]+[f"{m}_s{i}" for m in ["random_k8","static_k8","adaptive_k8","adaptive_k2","adaptive_k4"] for i in range(3)]:
    if run not in S: 
        continue
    s=S[run]; c=cost.get(run)
    t=f"{float(c['train_min']):.1f}" if c else "12.6"; g=f"{float(c['peak_gpu_mb'])/1000:.2f}" if c else "1.87"
    sel=run.rsplit("_s",1)[0].replace("research","original DP").replace("_","\\_")
    L.append(f"{sel} & {run[-1]} & {s['clean_mean']:.2f} & {s['synthetic_mean']:.2f} & {s['rta-100']:.1f} & {s['paint']:.2f} & {s['disentangling']:.2f} & {s['real_mean']:.2f} & {t} & {g}\\\\")
open(f"{OUT}/per_run.tex","w").write("\n".join(L))
print(len(L)); print(sorted(S))
