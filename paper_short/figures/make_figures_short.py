"""Stage 1-3 figures of the short paper (Stage 2 defect only: motif, guard, size-normalised gain, granularity rule;
NO merge and NO boundary moves). Reuses the drawing code of ../../paper/figures/make_figures.py unchanged;
every partition is computed by kaggle-tpoc-lpa/tpoc_lpa.py and checked against tpoc_lpa() below.
Run:  python3 make_figures_short.py   -> writes fig_*.tex and numbers.json next to this file."""
import json, os, sys
OUT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(OUT, "..", "..", "paper", "figures"))
import make_figures as MF
from make_figures import *          # Fig, row, stats, figure, layout, colours, PH, PWD, FR, EX_SPEC, PREAMBLE, ...
OUT = os.path.dirname(os.path.abspath(__file__))   # re-set: the import * above overwrites OUT with the main paper's folder

SHORT = dict(sim="tri_overlap", guard=True, refine="granularity")    # configuration of the short paper (M1-M4)


def _example():
    G, truth = planted(*EX_SPEC); r = pipeline(G)
    full = T.tpoc_lpa(G, **SHORT)
    assert full[0] == r["S2"], "short-pipeline trace disagrees with tpoc_lpa()"
    r["ov_s"] = T.community_label_filtering(G, r["NI"], r["S2"], 0.8)
    assert full[1] == r["ov_s"], "Stage 3 trace disagrees with tpoc_lpa()"
    pos, _ = layout(G, truth, seed=3)
    col = colours(r["S2"], truth, [r["L1"], r["g1"], r["base"]])
    return G, truth, r, pos, col


MF._example = _example              # MF.fig_stage1() then uses the same layout and colours
N = {}


def fig_stage2():
    G, truth, r, pos, col = _example()
    b = r["base"]; assert r["g0"] == r["L1"] and r["refined"]
    F = Fig()
    row(F, G, pos, col, items=[
        dict(lab=r["L1"], title="(a) Stage 1 result", stat=stats(G, r["L1"], truth)),
        dict(lab=b, title="(b) plain-sum run, $\\gamma{=}0$ (TPOC-LPA rule)",
             stat=stats(G, b, truth) + "\\\\\\textit{lower $Q$ than (a): guard keeps (a)}", arrow="plain sum"),
        dict(lab=r["g1"], title="(c) size-normalised run, $\\gamma{=}1$",
             stat=stats(G, r["g1"], truth) + f"\\\\\\textit{{${k(r['g1'])}\\le1.5\\times{k(r['L1'])}$ communities: kept}}",
             arrow="normalised", kw=dict(frame=FR)),
    ])
    N["stage2"] = {x: dict(k=k(r[x]), Q=round(Q(G, r[x]), 3), NMI=round(NMI(G, r[x], truth), 3)) for x in ("L1", "base", "g1")}
    cap = ("Community evolution (Stage~2) of the proposed method on the example network of Fig.~\\ref{fig:stage1}: "
           "two evolution runs from the Stage~1 result and the choice between them by the granularity rule. The green frame marks the run that is kept.")
    return figure(F.tex(), cap, "fig:stage2")


def fig_stage3():
    G, truth, r, pos, col = _example(); NI = r["NI"]; S = r["S2"]
    det = stage3_detail(G, NI, S)
    for i, d in det.items(): d["keep"] = sorted(set(d["keep"]) | {S[i]})     # the library also keeps the own label
    keep2 = sorted(i for i, d in det.items() if len(d["keep"]) > 1)
    assert keep2 == sorted(v for v, s_ in r["ov_s"].items() if len(s_) > 1)
    notes = {i: "(" + ", ".join(str(c) for c in sorted(d["was"])) + ")" for i, d in det.items()}
    PH3 = 5.6; pos3 = ScaledLayout(pos, PWD - 0.5, PH - 0.5)
    F = Fig()
    row(F, G, pos3, col, ph=PH3, items=[
        dict(lab=S, title="(a) Stage 2 result"),
        dict(lab=S, title="(b) candidate labels of boundary nodes", arrow="WAS", kw=dict(notes=notes, rings=keep2)),
        dict(lab=S, title="(c) overlapping communities", arrow="$\\beta{=}0.8$", kw=dict(overlap=r["ov_s"])),
    ])
    N["stage3"] = {str(i): dict(was={str(c): round(w, 3) for c, w in d["was"].items()}, keep=d["keep"]) for i, d in det.items()}
    N["stage3_overlap_nodes"] = keep2
    cap = ("Community label filtering (Stage~3, unchanged from TPOC-LPA) on the example network of Fig.~\\ref{fig:stage1}. "
           "In (b) each boundary node lists the communities among its neighbours (by core node); in (c) two-coloured nodes belong to two communities.")
    return figure(F.tex(), cap, "fig:stage3")


if __name__ == "__main__":
    figs = dict(stage1=MF.fig_stage1().replace("of SN-LPA ", ""), stage2=fig_stage2(), stage3=fig_stage3())
    for name, tex in figs.items():
        open(os.path.join(OUT, f"fig_{name}.tex"), "w").write(tex)
    open(os.path.join(OUT, "fig_preamble.tex"), "w").write(PREAMBLE + "\n")
    N["stage1"] = MF.NUMBERS.get("stage1")
    json.dump(N, open(os.path.join(OUT, "numbers.json"), "w"), indent=1, default=str)
    print("wrote", ", ".join(f"fig_{n}.tex" for n in figs)); print(json.dumps(N["stage2"]), N["stage3_overlap_nodes"])
