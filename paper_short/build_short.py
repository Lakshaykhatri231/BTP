"""Builds main.tex of the SHORT paper (Stage 2 defect only: motif similarity, best-iterate guard, size-normalised gain,
granularity rule = code CHANGE 1-4, i.e. tpoc_lpa(sim="tri_overlap", guard=True, refine="granularity")).
Every table number is read from result files:
  ours / ablation on real + synthetic graphs : kaggle-tpoc-lpa/data/phase4_cache/rec_*.json  (S5 selector, rho=1.5)
  ours on SNAP graphs                        : runs/snap_<g>.log            (phase4_vs_paper.py snap <g>, config "refine")
  ours on the paper's LFR settings N1-N6     : runs/lfr_short.json          (runs/run_lfr_short.py)
  baselines on the same graphs               : kaggle-tpoc-lpa/phase6_baselines/results/{real_*,lfr_N*}.json
  published numbers of the base paper        : kaggle-tpoc-lpa/phase6_baselines/paper_numbers.py (copied from its tables)
  email-Eu Stage-2 rounds                    : ../paper/figures/email_rounds.json
Run: python3 build_short.py  -> main.tex ; then: tectonic main.tex"""
import json, os, re, sys, statistics as st
H = os.path.dirname(os.path.abspath(__file__))
KT = os.path.join(H, "..", "kaggle-tpoc-lpa"); P6 = os.path.join(KT, "phase6_baselines")
sys.path.insert(0, P6); sys.path.insert(0, KT)
import paper_numbers as PN
CACHE = os.path.join(KT, "data", "phase4_cache")
RHO = 1.5


def rec(g): return json.load(open(f"{CACHE}/rec_{g}.json"))
def sel(r): return "gamma1" if r["gamma1"]["nc"] <= RHO * r["phase3"]["nc"] else "phase3"   # granularity rule (S5)
def ours(r): return r[sel(r)]
def f4(x): return "--" if x is None else f"{x:.4f}"


def snap_ours(g):
    line = [l for l in open(f"{H}/runs/snap_{g}.log") if l.startswith("RESULT")][0]
    d = {m.group(1): float(m.group(2)) for m in re.finditer(r"(\w[\w+]*)=([\d.]+)/", line)}
    return d["refine"], d["base"]


def table(env, caption, label, colspec, header, body, size="\\scriptsize", pos="!t", width=None):
    tab = "tabular*" if width else "tabular"
    open_ = f"\\begin{{tabular*}}{{{width}}}{{@{{\\extracolsep{{\\fill}}}}{colspec}}}" if width else f"\\begin{{tabular}}{{{colspec}}}"
    return "\n".join([f"\\begin{{{env}}}[{pos}]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}", size, open_, "\\toprule",
                      header + " \\\\", "\\midrule"] + body + ["\\bottomrule", f"\\end{{{tab}}}", f"\\end{{{env}}}"])


def boldrow(vals):
    b = max(v for v in vals if v is not None)
    return [("\\textbf{%s}" % f4(v)) if v is not None and v >= b - 1e-12 else f4(v) for v in vals]


NUM = {}   # numbers quoted in the text, written to numbers_text.json for checking

# ---------------------------------------------------------------- Table: the paper's own benchmarks
LS = json.load(open(f"{H}/runs/lfr_short.json"))
P6R = {g: json.load(open(f"{P6}/results/lfr_{g}.json")) for g in ("N1", "N2", "N3", "N4", "N5", "N6")}
rows = []
for g, nm in (("karate", "Karate"), ("dolphin", "Dolphin"), ("football", "Football")):
    r = rec(g); rows.append((nm, PN.T8[g][-1], r["base"]["nmi"], ours(r)["nmi"]))
for i, g in enumerate(("N1", "N2", "N3", "N4", "N5", "N6")):
    ks = [k for k in LS if k.startswith(g + "|")]
    assert len(ks) == 5, (g, len(ks))
    rep = st.mean(LS[k]["repro"]["NMI"] for k in ks); sh = st.mean(LS[k]["short"]["NMI"] for k in ks)
    p6 = st.mean(v["TPOC-LPA (repro)"]["NMI"] for v in P6R[g]["per_seed"].values())
    assert abs(p6 - rep) < 1e-9, f"reproduction differs from phase6 run on {g}: {rep} vs {p6}"
    NUM[f"{g}_wins"] = sum(LS[k]["short"]["NMI"] > LS[k]["repro"]["NMI"] + 1e-9 for k in ks)
    NUM[f"{g}_losses"] = sum(LS[k]["short"]["NMI"] < LS[k]["repro"]["NMI"] - 1e-9 for k in ks)
    rows.append((f"{g} ($n{{=}}{P6R[g]['params']['n']}$, $\\mu{{=}}{P6R[g]['params']['mu']}$)", PN.T10["TPOC-LPA"][i], rep, sh))
NUM["bench"] = rows
T_BENCH = table("table", "NMI on the benchmarks of the base paper: published value, our re-implementation (TPOC$^{\\dagger}$) and the proposed Stage~2 (Ours). LFR rows: mean of 5 graphs.",
                "tab:bench", "lrrr", "Network & Published & TPOC$^{\\dagger}$ & Ours",
                [f"{n} & {f4(a)} & {f4(b)} & {f4(c)} \\\\" for n, a, b, c in rows])

# ---------------------------------------------------------------- Table: real networks with baselines
ALGS = ["Fastgreedy", "LPA", "Louvain", "Walktrap", "Infomap*", "TPOC-LPA (repro)"]
HDR = ["FG", "LPA", "Louv.", "Walk.", "Info.$^{*}$", "TPOC$^{\\dagger}$", "Ours"]
REAL = [("karate", "Karate"), ("dolphin", "Dolphin"), ("football", "Football"), ("polbooks", "Polbooks"), ("polblogs", "Polblogs"), ("email-Eu", "email-Eu"),
        ("cora", "Cora"), ("citeseer", "Citeseer"), ("amazon", "SNAP-Amazon"), ("youtube", "SNAP-Youtube"), ("dblp", "SNAP-DBLP")]
body, allrows = [], []
for g, nm in REAL:
    d = json.load(open(f"{P6}/results/real_{g}.json"))["algs"]
    vals = [d[a]["NMI"] for a in ALGS]
    if g in ("amazon", "youtube", "dblp"):
        o, b = snap_ours(g); assert abs(b - vals[-1]) < 6e-5, (g, b, vals[-1])
    else:
        r = rec(g); o = ours(r)["nmi"]; assert abs(r["base"]["nmi"] - vals[-1]) < 1e-9, (g, r["base"]["nmi"], vals[-1])
    vals.append(o); allrows.append(vals)
    body.append(f"{nm} & " + " & ".join(boldrow(vals)) + " \\\\")
means = [st.mean(v[i] for v in allrows) for i in range(len(HDR))]
ranks = [st.mean(1 + sum(1 for x in v if x > v[i] + 1e-12) for v in allrows) for i in range(len(HDR))]
body += ["\\midrule", "Mean & " + " & ".join(f4(x) for x in means) + " \\\\", "Mean rank & " + " & ".join(f"{x:.2f}" for x in ranks) + " \\\\"]
NUM["real_means"] = dict(zip(HDR, means)); NUM["real_ranks"] = dict(zip(HDR, ranks))
T_REAL = table("table*", "NMI on real networks, all methods run on the same graphs with the same metric code (best value per row in bold).", "tab:real",
               "l" + "r" * len(HDR), "Network & " + " & ".join(HDR), body, size="\\footnotesize", width="\\textwidth")

# ---------------------------------------------------------------- Table: ablation (dev graphs)
def lfr15(mu):
    gs = [f"lfr1000_mu{mu}_s{s}" for s in list(range(1, 6)) + list(range(11, 21))]
    return [rec(g) for g in gs]
COLS = [("karate", "Kar."), ("dolphin", "Dol."), ("polbooks", "Pbk."), ("football", "Fbl."), ("email-Eu", "email")]
CONF = [("TPOC$^{\\dagger}$ (Eq.~\\eqref{eq:stage2})", lambda r: r["base"]), ("+ guard", lambda r: r["jac_guard"]), ("+ motif + guard", lambda r: r["phase3"]),
        ("motif + $\\gamma{=}1$ only", lambda r: r["gamma1"]), ("Ours (+ granularity rule)", ours)]
body = []
for nm, fn in CONF:
    vals = [fn(rec(g))["nmi"] for g, _ in COLS] + [st.mean(fn(r)["nmi"] for r in lfr15(mu)) for mu in ("0.6", "0.7")]
    body.append(f"{nm} & " + " & ".join(f"{v:.4f}" for v in vals) + " \\\\")
NUM["ablation_lfr06"] = [st.mean(fn(r)["nmi"] for r in lfr15("0.6")) for _, fn in CONF]
T_ABL = table("table*", "Ablation: NMI of each step on development graphs (LFR columns: $n{=}1000$, mean of 15 graphs).", "tab:abl",
              "lrrrrrrr", "Configuration & " + " & ".join(h for _, h in COLS) + " & LFR $\\mu{=}0.6$ & LFR $\\mu{=}0.7$", body, size="\\footnotesize", width="\\textwidth", pos="!t")

# ---------------------------------------------------------------- Table: held-out and fresh graphs
FAM = [("LFR $n{=}1000$, $\\mu{=}0.5$--$0.7$", lambda g: g.startswith("lfr1000_") and int(g.rsplit("_s", 1)[1]) >= 11),
       ("LFR $n{=}5000$, $\\mu{=}0.5$--$0.7$", lambda g: g.startswith("lfr5000_")),
       ("LFR $n{=}10000$, $\\mu{=}0.5$--$0.7$", lambda g: g.startswith("lfr10000_")),
       ("coarse LFR, $n{=}1000$", lambda g: g.startswith("coarse1000_")),
       ("small LFR, $n{=}150$", lambda g: g.startswith("small150_"))]
allg = [f[4:-5] for f in os.listdir(CACHE) if f.startswith("rec_")]
body, W, T_, L_ = [], 0, 0, 0
for nm, fn in FAM:
    gs = sorted(g for g in allg if fn(g)); rs = [rec(g) for g in gs]
    w = sum(ours(r)["nmi"] > r["base"]["nmi"] + 1e-9 for r in rs); l = sum(ours(r)["nmi"] < r["base"]["nmi"] - 1e-9 for r in rs)
    W += w; L_ += l; T_ += len(rs) - w - l
    body.append(f"{nm} & {len(rs)} & {st.mean(r['base']['nmi'] for r in rs):.4f} & {st.mean(ours(r)['nmi'] for r in rs):.4f} & {w}/{len(rs) - w - l}/{l} \\\\")
assert W + T_ + L_ == 72, W + T_ + L_
NUM["heldout_WTL"] = (W, T_, L_)
body.append("\\midrule")
for g, nm, tag in (("amazon_computers", "Amazon Computers", "H"), ("coauthor_cs", "Coauthor-CS", "H"), ("coauthor_physics", "Coauthor-Physics", "H"),
                   ("cora_ml", "Cora-ML", "F"), ("pubmed", "Pubmed", "F"), ("dblp_authors", "DBLP-authors", "F")):
    r = rec(g); a, b = r["base"]["nmi"], ours(r)["nmi"]
    d = b - a; ds = f"{d:+.4f}"
    body.append(f"{nm}$^{{\\mathrm{{{tag}}}}}$ & 1 & {a:.4f} & {b:.4f} & {('$\\mathbf{' + ds + '}$') if d < -0.005 else ds} \\\\")
    NUM[g] = (a, b, r["base"]["nc"], ours(r)["nc"])
T_HELD = table("table", "NMI on graphs not used for design. Synthetic rows: mean over the graphs; last column better/equal/worse than TPOC$^{\\dagger}$. Real rows: H = held-out, F = fresh; last column the difference (bold: loss above 0.005).",
               "tab:held", "lrrrr", "Graphs & \\# & TPOC$^{\\dagger}$ & Ours & $\\Delta$ / W/T/L", body)

# ---------------------------------------------------------------- Table: email-Eu Stage-2 rounds
ER = json.load(open(f"{H}/../paper/figures/email_rounds.json"))["jaccard"]
r = rec("email-Eu"); NUM["email"] = dict(rounds=ER, gamma1=r["gamma1"], phase3=r["phase3"])
body = [f"Stage 1 (round 0) & {ER[0][1]} & {ER[0][2]:.3f} & {ER[0][3]:.3f} \\\\"]
body += [f"Stage 2, round {t} & {k} & {q:.3f} & {n:.3f} \\\\" for t, k, q, n in ER[1:3]]
body += ["\\midrule", f"Stage 2 with $\\gamma{{=}}1$ (final) & {r['gamma1']['nc']} & {r['gamma1']['q']:.3f} & {r['gamma1']['nmi']:.3f} \\\\"]
T_EMAIL = table("table", "Stage~2 of TPOC-LPA on email-Eu (986 nodes, 42 departments), round by round, and the size-normalised run.", "tab:email",
                "lrrr", "Partition & Comm. & $Q$ & NMI", body)

# ---------------------------------------------------------------- figures and assembly
FIG = {f"@@FIG_{n.upper()}@@": open(f"{H}/figures/fig_{n}.tex").read() for n in ("preamble", "stage1", "stage2", "stage3")}
tpl = open(f"{H}/template.tex").read()
for k, v in dict(T_BENCH=T_BENCH, T_REAL=T_REAL, T_ABL=T_ABL, T_HELD=T_HELD, T_EMAIL=T_EMAIL).items():
    tpl = tpl.replace(f"@@{k}@@", v)
for k, v in FIG.items():
    tpl = tpl.replace(k, v)
# numbers typed in the text of Sec. V-B are checked here
_d = {n: (b, c) for n, a, b, c in NUM["bench"]}
_k = [k for k in _d if "0.6" in k]
assert [round(_d[k][1] - _d[k][0], 3) for k in _k] == [0.027, 0.004, 0.001], [_d[k] for k in _k]
assert sum(NUM[f"{g}_wins"] for g in ("N2", "N4", "N6")) == 12 and sum(NUM[f"{g}_losses"] for g in ("N2", "N4", "N6")) == 3
_h = [rec(f"lfr1000_mu0.6_s{s}") for s in range(11, 21)]
assert round(st.mean(r["base"]["nmi"] for r in _h), 4) == 0.9308 and round(st.mean(ours(r)["nmi"] for r in _h), 4) == 0.9661
assert all(ours(r)["nmi"] > r["base"]["nmi"] for r in _h)
gap = max(a - c for n, a, b, c in NUM["bench"][3:] if "0.6" in n)      # largest shortfall vs published at mu=0.6
NUM["gap_mu06"] = gap
TXT = dict(GAP_N=f"{gap:.4f}", RANK_OURS=f"{NUM['real_ranks']['Ours']:.2f}", MEAN_OURS=f"{NUM['real_means']['Ours']:.4f}",
           MEAN_INFO=f"{NUM['real_means']['Info.$^{*}$']:.4f}", MEAN_TPOC=f"{NUM['real_means']['TPOC$^{\\dagger}$']:.4f}",
           HW=str(NUM["heldout_WTL"][0]), HT=str(NUM["heldout_WTL"][1]), HL=str(NUM["heldout_WTL"][2]))
for k, v in TXT.items():
    tpl = tpl.replace(f"@@{k}@@", v)
assert "@@" not in tpl, re.findall(r"@@\w+@@", tpl)
open(f"{H}/main.tex", "w").write(tpl)
json.dump(NUM, open(f"{H}/numbers_text.json", "w"), indent=1, default=str)
print("wrote main.tex", len(tpl))
