"""Builds Grp141_PPT.pptx, the SN-LPA end-semester review deck.
Every number on the slides comes from the end-sem report (endsem_report/main.tex)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION, XL_MARKER_STYLE, XL_TICK_LABEL_POSITION
from pptx.enum.dml import MSO_LINE_DASH_STYLE

HERE = os.path.dirname(os.path.abspath(__file__))
IMG = os.path.join(HERE, "img")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "Grp141_PPT.pptx")

prs = new_deck()
L, C, R = PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.RIGHT
TOP, MID, BOT = MSO_ANCHOR.TOP, MSO_ANCHOR.MIDDLE, MSO_ANCHOR.BOTTOM
n = 0


def nxt(bg=WHITE):
    global n
    n += 1
    return blank(prs, bg), n


# ---------------------------------------------------------------- example graph (from the worked example)
POS = {1: (0.315, 1.895), 2: (2.357, 1.535), 3: (0.673, 0.904), 4: (1.334, 1.723), 5: (1.687, 0.711),
       6: (0.968, 2.724), 7: (2.738, 0.548), 8: (4.875, 0.678), 9: (3.497, 1.556), 10: (4.532, 1.927),
       11: (3.715, 2.584), 12: (3.848, 0.521), 13: (0.730, 3.750), 14: (2.863, 3.208), 15: (1.997, 2.538),
       16: (1.767, 3.571)}
EDGES = [(1, 3), (1, 4), (1, 5), (1, 6), (1, 15), (2, 3), (2, 4), (2, 5), (2, 6), (2, 7), (2, 9), (3, 5), (5, 7),
         (6, 13), (8, 12), (9, 10), (9, 11), (9, 12), (10, 11), (11, 14), (13, 16), (14, 15), (15, 16)]
COMM = {**{k: BLUE for k in range(1, 8)}, **{k: ACC for k in range(8, 13)}, **{k: GREEN for k in range(13, 17)}}


def draw_graph(s, x0, y0, w, h, r=0.19, edge="4A5568", ew=1.25, size=10, ring=None, colors=None):
    xs = [p[0] for p in POS.values()]; ys = [p[1] for p in POS.values()]
    sc = min(w / (max(xs) - min(xs)), h / (max(ys) - min(ys)))
    ox = x0 + (w - sc * (max(xs) - min(xs))) / 2
    oy = y0 + (h - sc * (max(ys) - min(ys))) / 2
    P = {k: (ox + sc * (v[0] - min(xs)), oy + sc * (max(ys) - v[1])) for k, v in POS.items()}
    for a, b in EDGES:
        arrow(s, *P[a], *P[b], color=edge, width=ew, head=False)
    cols = colors or COMM
    for k, (cx, cy) in P.items():
        node(s, cx, cy, r, cols[k], str(k), size=size, line=ring, lw=1.25 if ring else 1.0)
    return P


# ================================================================ 1. title
s, k = nxt(INK)
text(s, 0.75, 0.75, 7, 0.3, "B.TECH PROJECT  ·  END-SEMESTER REVIEW  ·  DECEMBER 2026", size=10.5, bold=True,
     color="F4A27F", spc=120)
text(s, 0.75, 1.3, 6.6, 1.0, "SN-LPA", size=60, bold=True, font=HEAD, color=WHITE)
text(s, 0.75, 2.45, 6.3, 1.3, "A Three-Stage Label Propagation Algorithm with Size-Normalised Community Evolution",
     size=21, color="D5DAE1", font=HEAD, line=1.1)
draw_graph(s, 7.55, 0.85, 5.1, 3.6, r=0.2, edge="56627A", ew=1.25)
for i, (lab, val) in enumerate([("TEAM", "Lakshay  (2023UCA1838)\nAman Tomar  (2023UCA1818)"),
                                ("SUPERVISOR", "Dr. Vandana Bhatia"),
                                ("DEPARTMENT", "Computer Science and Engineering, NSUT"),
                                ("GROUP", "141")]):
    x = [0.75, 4.35, 7.25, 11.2][i]
    w = [3.4, 2.7, 3.8, 1.4][i]
    text(s, x, 5.85, w, 0.25, lab, size=9.5, bold=True, color="F4A27F", spc=100)
    text(s, x, 6.15, w, 0.8, val.split("\n"), size=13, color=WHITE, line=1.15)
notes(s, "Good morning. We are group 141, Lakshay and Aman, supervised by Dr. Vandana Bhatia. "
         "Our project starts from a 2026 community detection paper, TPOC-LPA. We found that one line of its second "
         "stage has no control over community size, and SN-LPA is our fix. The graph on the right is the small "
         "example we will come back to later.")

# ================================================================ 2. agenda
s, k = nxt()
header(s, "Agenda", "What This Review Covers")
items = [("01", "Motivation", "What community detection is, the base paper, and where it breaks.", BLT),
         ("02", "Baseline and diagnosis", "TPOC-LPA's three stages and why its Stage 2 collapses.", BLT),
         ("03", "Proposed method", "SN-LPA: six opt-in changes, the granularity rule and a worked example.", ORT),
         ("04", "Evaluation", "Development, held-out and fresh graphs; seven methods; one metric code.", GRY),
         ("05", "Results", "Reproduction, real and LFR benchmarks, ablation, held-out graphs, overlap, speed.", GRY),
         ("06", "Deliverables and outlook", "Mid-sem plan against what we delivered, future work, takeaways.", GRY)]
for i, (num, t, d, f) in enumerate(items):
    x = 0.6 + (i % 3) * 4.1
    y = 1.75 + (i // 3) * 2.55
    box(s, x, y, 3.85, 2.3, fill=f)
    text(s, x + 0.3, y + 0.25, 1.5, 0.6, num, size=30, bold=True, font=HEAD, color=(ACC if f == ORT else BLUE if f == BLT else INK))
    text(s, x + 0.3, y + 0.95, 3.3, 0.4, t, size=17, bold=True, color=INK)
    text(s, x + 0.3, y + 1.4, 3.3, 0.8, d, size=13, color=TEXT, line=1.1)
footer(s, k)
notes(s, "The talk has six parts. Most of the time goes to parts three and five: the method and the results.")

# ================================================================ 3. what is community detection
s, k = nxt()
header(s, "01 · Motivation", "Finding Groups in a Network")
text(s, 0.6, 1.65, 6.4, 0.9, [[("A community", {"b": True}), " is a set of nodes that are densely linked to each other "
     "and only loosely linked to the rest: friend circles, research fields, product categories."]], size=15, line=1.15)
rows = [("Label propagation (LPA)", "Every node keeps taking the most common label among its neighbours. "
         "One pass costs O(m), and the number of communities does not have to be given.", BLUE, BLT),
        ("Where it struggles", "Ties are broken at random, so two runs can disagree, and on some graphs one label "
         "spreads over everything.", ACC, ORT),
        ("Overlap", "Real nodes often belong to two groups at once, like a researcher in two fields, so a good "
         "method should allow more than one label.", GREEN, GRT)]
for i, (t, d, c, f) in enumerate(rows):
    y = 2.75 + i * 1.35
    box(s, 0.6, y, 6.4, 1.15, fill=f)
    node(s, 1.05, y + 0.575, 0.22, c)
    text(s, 1.5, y + 0.15, 5.3, 0.3, t, size=14, bold=True, color=INK)
    text(s, 1.5, y + 0.45, 5.3, 0.7, d, size=12.5, color=TEXT, line=1.1)
box(s, 7.45, 1.65, 5.3, 4.95, fill=GRY)
draw_graph(s, 7.85, 2.0, 4.5, 3.75, r=0.2, edge="9AA3AF", ew=1.25)
text(s, 7.75, 5.95, 4.7, 0.5, "Three planted communities: nodes 1–7, 8–12 and 13–16. "
     "Most edges stay inside a group; a few cross over.", size=11, italic=True, color=MUTED, align=C)
footer(s, k)
notes(s, "Quick background. Community detection finds groups like these three. Label propagation is the cheapest "
         "way to do it, but it is unstable, and it can let one label take over the whole graph. Keep that last "
         "failure in mind, because it comes back.")

# ================================================================ 4. base paper
s, k = nxt()
header(s, "01 · Motivation · Base paper", "TPOC-LPA: Label Propagation in Three Stages")
text(s, 0.6, 1.45, 12, 0.3, "Kong et al., Expert Systems with Applications, 2026. Reports the best NMI among seven "
     "methods on its real and synthetic benchmarks.", size=12.5, italic=True, color=MUTED)
stages = [("STAGE 1", "Community pre-selection", "Grow a community around the most important free node while "
           "its tightness–sparsity score (CTS) does not fall.", BLUE, BLT,
           ["CTS = CT / (1 + CS)",
            ("CT = internal edges ÷ members;  CS = share of the community's edges that leave it. "
             "A neighbour joins if CTS ≥ α · previous CTS.")],
           "Seed communities, one around each core node"),
          ("STAGE 2", "Community evolution", "Each node moves to the neighbouring community with the highest "
           "total attractiveness  Σ A(i, j).", ACC, ORT,
           ["A(c, i) = Σ A(i, j),  j ∈ N(i) ∩ c",
            ("A(i, j) = NI(i) · NI(j) / (2 − Jaccard(i, j))². "
             "Repeated over all nodes until no label changes.")],
           "One community per node (disjoint partition)"),
          ("STAGE 3", "Community label filtering", "A boundary node keeps an extra label if its weighted "
           "affiliation (WAS) is high enough. This gives overlap.", GREEN, GRT,
           [["WAS(i, c) = Σ NI(j),  j ∈ N(i) ∩ c", "                ÷ Σ NI(j),  j ∈ N(i)"],
            ("Share of i's neighbour importance that lies in c. "
             "Node i keeps label c if WAS(i, c) ≥ β · its average WAS (β = 0.8).")],
           "Overlapping communities")]
for i, (kk, t, d, c, f, (formula, expl), out) in enumerate(stages):
    x = 0.6 + i * 4.2
    box(s, x, 2.0, 3.75, 4.8, fill=f)
    text(s, x + 0.25, 2.18, 3.3, 0.25, kk, size=9.5, bold=True, color=c, spc=100)
    text(s, x + 0.25, 2.45, 3.3, 0.35, t, size=16, bold=True, color=INK)
    text(s, x + 0.25, 2.9, 3.3, 1.0, d, size=12.5, line=1.1)
    box(s, x + 0.2, 3.95, 3.35, 1.75, fill=WHITE)
    label(s, x + 0.38, 4.07, 3.0, "Key score", color=c)
    text(s, x + 0.38, 4.37, 3.0, 0.5, formula, size=12.5, bold=True, color=INK, line=1.05)
    text(s, x + 0.38, 4.92, 3.0, 0.75, expl, size=10.5, color=MUTED, line=1.08)
    label(s, x + 0.25, 5.88, 3.3, "Output", color=c)
    text(s, x + 0.25, 6.15, 3.3, 0.55, out, size=12.5, bold=True, color=INK, line=1.05)
    if i < 2:
        arrow(s, x + 3.8, 4.4, x + 4.15, 4.4, color=MUTED, width=2)
footer(s, k)
notes(s, "This is the base paper. Three stages: seed communities, let nodes move to the most attractive community, "
         "then let boundary nodes keep a second label.")

# ================================================================ 5. it breaks
s, k = nxt()
header(s, "01 · Motivation · The problem", "It Breaks on Graphs It Was Not Tested On")
cards = [("COLLAPSE  ·  EMAIL-EU-CORE", "335 → 1", "communities after two rounds of Stage 2. NMI falls from 0.54 to "
          "0.00, on a graph with 42 departments.", ACC, ORT),
         ("COLLAPSE  ·  LFR, μ = 0.7", "0.05", "mean NMI over 15 synthetic graphs with strong mixing.", ACC, ORT),
         ("FRAGMENTS  ·  CORA", "214", "communities for 7 classes. Sparse nodes never see a sum big enough to switch.",
          BLUE, BLT)]
for i, (kk, big, d, c, f) in enumerate(cards):
    x = 0.6 + i * 4.1
    box(s, x, 1.7, 3.85, 3.1, fill=f)
    text(s, x + 0.3, 1.95, 3.4, 0.25, kk, size=9.5, bold=True, color=c, spc=100)
    text(s, x + 0.3, 2.35, 3.4, 1.0, big, size=48, bold=True, font=HEAD, color=c)
    text(s, x + 0.3, 3.5, 3.3, 1.2, d, size=13.5, line=1.12)
box(s, 0.6, 5.1, 12.1, 1.15, fill=INK)
text(s, 0.95, 5.1, 11.4, 1.15, [[("Both failures come from one line of the algorithm: ", {"b": True, "c": "F4A27F"}),
     ("the Stage 2 score, which has no term for how big a community already is.", {"c": WHITE})]],
     size=17, anchor=MID)
text(s, 0.6, 6.45, 12.1, 0.4, "Plain LPA in igraph also scores 0.01 on email-Eu: this is the classic LPA failure, "
     "which TPOC-LPA's extra structure was meant to prevent.", size=11.5, italic=True, color=MUTED)
footer(s, k)
notes(s, "We expected TPOC-LPA to work outside its own benchmarks. It does not. On email-Eu, Stage 1 gives a "
         "reasonable 335 communities, and two rounds of Stage 2 later everything is one community. On strongly mixed "
         "LFR graphs the NMI is 0.05. And on sparse graphs like Cora the opposite happens. Same stage, both directions.")

# ================================================================ 6. gaps -> contributions
s, k = nxt()
header(s, "01 · Motivation", "Research Gaps and Our Contributions")
label(s, 0.6, 1.55, 5.5, "Gap in prior work")
label(s, 7.05, 1.55, 5.5, "Our contribution", color=ACC)
gaps = [("TPOC-LPA's Stage 2 has no size correction; dense and mixed graphs were never studied.",
         "A diagnosis: the published rule is the γ = 0 end of the LPAm family, traced round by round."),
        ("Size corrections (LPAm) fix dense graphs but over-split coarse ground truth.",
         "A label-free granularity rule that runs both ends and picks one by scale."),
        ("Merges after propagation use modularity, whose resolution limit can wreck a partition.",
         "A merge ordered by ΔQ but stopped where the map equation is lowest."),
        ("Boundary nodes are never re-examined once propagation stops.",
         "Synwalk-scored boundary moves, kept only if the regularised codelength falls."),
        ("Gains are usually shown on the same graphs they were designed on.",
         "Separate development, held-out and fresh graphs, with an adoption rule fixed in advance.")]
for i, (g, c) in enumerate(gaps):
    y = 1.9 + i * 0.97
    box(s, 0.6, y, 5.9, 0.8, fill=GRY)
    text(s, 0.85, y, 5.5, 0.8, g, size=12.5, anchor=MID, line=1.05)
    arrow(s, 6.6, y + 0.4, 6.95, y + 0.4, color=ACC, width=2)
    box(s, 7.05, y, 5.65, 0.8, fill=ORT)
    text(s, 7.3, y, 5.25, 0.8, c, size=12.5, anchor=MID, line=1.05)
footer(s, k)
notes(s, "From the literature survey we took five gaps. Each one maps to something we built or did. "
         "The last row is about method, not algorithm: we kept test graphs separate from design graphs.")

# ================================================================ 7. baseline architecture
s, k = nxt()
header(s, "02 · Baseline", "Baseline Architecture: TPOC-LPA")
picture(s, os.path.join(IMG, "flow_base.png"), (W - 5.55 * 211.34 / 532.2) / 2, 1.45, h=5.55, name="Baseline flowchart",
        descr="Flowchart of TPOC-LPA: start, input graph, node importance, Stage 1 with an unlabelled-nodes loop, "
              "Jaccard similarity, Stage 2 with a labels-changed loop, Stage 3, output")
footer(s, k)
notes(s, "This is the published pipeline as a flowchart, with one colour per stage, and the formulas next to it. "
         "Stage 2 is marked: the community score is a plain sum over the node's neighbours in that community.")

# ================================================================ 8. diagnosis
s, k = nxt()
header(s, "02 · Diagnosis", "Stage 2 Rewards Size")
box(s, 0.6, 1.55, 12.1, 0.85, fill=ORT)
text(s, 0.9, 1.55, 11.6, 0.85, [[("Weak point.  ", {"b": True, "c": ACC}),
     "A community's score is a plain sum over the node's neighbours in it. A bigger community collects a bigger "
     "score just for being big, and nothing in the rule limits its size."]], size=14, anchor=MID, line=1.1)
# loop diagram
label(s, 0.6, 2.6, 5, "The feedback loop")
cx, cy = 3.25, 4.6
loop = [("Community grows", cx, cy - 1.45), ("More of node i's\nneighbours inside", cx + 2.0, cy),
        ("Bigger sum  Σ A", cx, cy + 1.45), ("More nodes join it", cx - 2.0, cy)]
for t, x, y in loop:
    b = box(s, x - 1.0, y - 0.36, 2.0, 0.72, fill=WHITE, line=ACC, lw=1.25)
    shape_text(b, t.split("\n"), size=12, bold=True, color=INK)
for (x1, y1, x2, y2) in [(cx + 1.0, cy - 1.45, cx + 2.0, cy - 0.38), (cx + 2.0, cy + 0.38, cx + 1.0, cy + 1.45),
                         (cx - 1.0, cy + 1.45, cx - 2.0, cy + 0.38), (cx - 2.0, cy - 0.38, cx - 1.0, cy - 1.45)]:
    arrow(s, x1, y1, x2, y2, color=ACC, width=2)
# email-Eu staircase
label(s, 6.9, 2.7, 5.8, "Email-Eu-core, round by round (42 departments)")
steps = [("Stage 1", "335", "communities", "NMI 0.54", BLUE, BLT), ("Round 1", "4", "communities", "NMI 0.06", ACC, ORT),
         ("Round 2", "1", "community", "NMI 0.00", ACC, ORT)]
for i, (t, big, unit, nmi, c, f) in enumerate(steps):
    x = 6.9 + i * 2.0
    box(s, x, 3.05, 1.7, 1.9, fill=f)
    text(s, x, 3.15, 1.7, 0.25, t.upper(), size=9.5, bold=True, color=c, align=C, spc=80)
    text(s, x, 3.42, 1.7, 0.7, big, size=34, bold=True, font=HEAD, color=c, align=C)
    text(s, x, 4.12, 1.7, 0.3, unit, size=11, color=TEXT, align=C)
    text(s, x, 4.45, 1.7, 0.3, nmi, size=12.5, bold=True, color=INK, align=C)
    if i < 2:
        arrow(s, x + 1.72, 4.0, x + 1.98, 4.0, color=MUTED, width=1.75)
box(s, 6.9, 5.25, 5.7, 1.1, fill=GRT)
text(s, 7.15, 5.25, 5.3, 1.1, [[("Same Stage 1 start, size-normalised Stage 2:  ", {"b": True, "c": GREEN}),
     ("17 communities, NMI 0.64", {"b": True, "c": INK})],
     "The published output (round 2) is the worst partition of the run."], size=12.5, anchor=MID, line=1.15)
text(s, 0.6, 6.55, 12.1, 0.35, "On sparse graphs the sums stay small everywhere and Stage 1 fragments are never "
     "merged: the opposite failure, from the same line.", size=11.5, italic=True, color=MUTED)
footer(s, k)
notes(s, "Here is why. If a community is bigger, a node next to it usually has more neighbours inside it, so the "
         "sum is bigger, so more nodes join, so it grows again. Nothing stops the loop. On email-Eu you can watch it: "
         "335 communities, then 4, then 1. The size-normalised version from the same start gives 17 and NMI 0.64.")

# ================================================================ 10. proposed architecture
s, k = nxt()
header(s, "03 · Proposed method", "SN-LPA Architecture")
picture(s, os.path.join(IMG, "flow_prop.png"), (W - 5.55 * 556.95 / 576.52) / 2, 1.45, h=5.55, name="SN-LPA flowchart",
        descr="Flowchart of SN-LPA: Stage 1, motif similarity, two Stage 2 runs (gamma 0 with guard, gamma 1), "
              "granularity rule, map-equation merge, Synwalk boundary moves gated by regularised L, Stage 3, output")
footer(s, k)
notes(s, "This is our pipeline, drawn in the same colours as the baseline so you can compare them. Stage 1 and "
         "Stage 3 are untouched. The motif similarity is computed once. Then Stage 2 runs twice, and the granularity "
         "rule picks one result. The two pink steps repair the scale and the boundary nodes before Stage 3.")

# ================================================================ 11. six modifications
s, k = nxt()
header(s, "03 · Proposed method", "Six Opt-In Modifications")
mods = [("Motif similarity", "Sim = c / (1 + c), with c the triangles on the edge, replaces Jaccard.",
         "Jaccard rates the strong link between two hubs as weak.", "STAGE 2", ACC, ORT),
        ("Best-iterate guard", "Return the Stage 2 round with the highest modularity, not the last one.",
         "On email-Eu the best round is Stage 1 itself.", "STAGE 2", ACC, ORT),
        ("Size-normalised attractiveness", "A second Stage 2 run with γ = 1: Σ A − s·S/W.",
         "Cancels the advantage that size alone gives.", "STAGE 2", ACC, ORT),
        ("Granularity rule", "Keep the γ = 1 result if it has at most 1.5× as many communities; else γ = 0.",
         "Chooses between the two ends without labels.", "STAGE 2", ACC, ORT),
        ("Map-equation merge", "Merge neighbouring communities in ΔQ order; stop where codelength L is lowest.",
         "Joins fragments without modularity's over-merging.", "STAGE 2", PINK, PKT),
        ("Synwalk boundary moves", "Move a boundary node if the Synwalk score J rises; undo all if regularised L "
         "does not fall.", "Fixes nodes left on the wrong side.", "STAGE 2", PINK, PKT)]
for i, (t, what, why, tag, c, f) in enumerate(mods):
    x = 0.6 + (i % 3) * 4.1
    y = 1.6 + (i // 3) * 2.42
    box(s, x, y, 3.85, 2.2, fill=f)
    text(s, x + 0.25, y + 0.18, 1.0, 0.5, f"{i + 1:02d}", size=22, bold=True, font=HEAD, color=c)
    text(s, x + 1.05, y + 0.27, 2.6, 0.25, tag, size=9, bold=True, color=c, spc=100, align=R)
    text(s, x + 0.25, y + 0.68, 3.4, 0.35, t, size=15, bold=True, color=INK)
    text(s, x + 0.25, y + 1.05, 3.4, 0.7, what, size=12, line=1.08)
    text(s, x + 0.25, y + 1.72, 3.4, 0.45, why, size=11, italic=True, color=MUTED, line=1.05)
box(s, 0.6, 6.47, 12.1, 0.45, fill=GRY)
text(s, 0.85, 6.47, 11.7, 0.45, "Every modification is a flag that defaults to off. With all flags off, the outputs "
     "are hash-identical to our TPOC-LPA re-implementation.", size=12, color=INK, anchor=MID)
footer(s, k)
notes(s, "These are the six changes. The first four change how Stage 2 runs; the last two finish Stage 2, just before Stage 3. Each is a flag, "
         "and with everything off the code gives exactly the published algorithm, which we checked by hashing outputs "
         "after every edit. That way every gain and every loss can be traced to one change.")

# ================================================================ 12. motif + guard
s, k = nxt()
header(s, "03 · Proposed method · Stage 2", "Better Similarity, Safer Stopping")
box(s, 0.6, 1.55, 5.95, 5.3, fill=ORT)
text(s, 0.85, 1.72, 5.5, 0.25, "01  ·  MOTIF SIMILARITY", size=9.5, bold=True, color=ACC, spc=100)
text(s, 0.85, 2.02, 5.5, 0.5, [[("Sim(i, j) = c / (1 + c)", {"f": HEAD, "i": True})]], size=20, color=INK)
text(s, 0.85, 2.55, 5.5, 0.35, "c = number of neighbours that i and j share (triangles on the edge)", size=11.5, color=MUTED)
label(s, 0.85, 3.15, 5.5, "Same ratio, different evidence", color=ACC)
table(s, 0.85, 3.5, [0.9, 0.95, 1.35, 1.4, 0.85],
      [["", "Shared c", "All neighbours", "Jaccard", "Motif"],
       ["Pair A", "2", "3", "2/3 = 0.67", "0.67"],
       ["Pair B", "20", "30", "20/30 = 0.67", ("0.95", {"b": True, "c": ACC})]],
      size=13, rowh=0.5, aligns=[L, C, C, C, C], fills={("row", 1): WHITE, ("row", 2): WHITE}, name="Motif table")
text(s, 0.85, 5.3, 5.5, 1.4, [[("Why: ", {"b": True}), "Jaccard is a ratio, so it ignores how much evidence there "
     "is. 2 of 3 and 20 of 30 both give 0.67, but 20 shared neighbours is far stronger evidence. Motif counts the "
     "shared neighbours, so more shared neighbours always means a stronger link."]], size=13.5, line=1.12)
box(s, 6.75, 1.55, 5.95, 5.3, fill=BLT)
text(s, 7.0, 1.72, 5.5, 0.25, "02  ·  BEST-ITERATE GUARD", size=9.5, bold=True, color=BLUE, spc=100)
text(s, 7.0, 2.02, 5.5, 0.5, [[("return  argmax", {"f": HEAD, "i": True}), ("t", {"f": HEAD, "i": True, "sz": 14}),
     ("  Q", {"f": HEAD, "i": True}), ("t", {"f": HEAD, "i": True, "sz": 14})]], size=20, color=INK)
text(s, 7.0, 2.55, 5.5, 0.35, "keep the round with the highest modularity, like keeping the best checkpoint",
     size=11.5, color=MUTED)
cd = CategoryChartData()
cd.categories = ["Stage 1", "Round 1", "Round 2"]
cd.add_series("Modularity Q", (0.105, 0.036, 0.0))
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(7.0), Inches(3.05), Inches(5.45), Inches(3.0), cd)
ch = gf.chart
ch.has_legend = False
ch.font.size = Pt(11); ch.font.name = BODY
ch.has_title = True
ch.chart_title.text_frame.text = "Email-Eu: modularity Q after each round"
ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(11.5)
ch.chart_title.text_frame.paragraphs[0].runs[0].font.bold = False
ch.chart_title.text_frame.paragraphs[0].runs[0].font.color.rgb = rgb(TEXT)
pl = ch.plots[0]; pl.gap_width = 70
pl.has_data_labels = True
dl = pl.data_labels; dl.number_format = '0.000'; dl.number_format_is_linked = False
dl.position = XL_LABEL_POSITION.OUTSIDE_END; dl.font.size = Pt(11); dl.font.color.rgb = rgb(TEXT)
ser = pl.series[0]
for j, col in enumerate([GREEN, C_OTHER, C_OTHER]):
    pt = ser.points[j]; pt.format.fill.solid(); pt.format.fill.fore_color.rgb = rgb(col)
va = ch.value_axis; va.visible = False; va.has_major_gridlines = False; va.maximum_scale = 0.13; va.minimum_scale = 0; va.major_unit = 0.05
ca = ch.category_axis; ca.tick_labels.font.size = Pt(11); ca.format.line.color.rgb = rgb(LINE)
ca.has_major_gridlines = False
text(s, 7.0, 6.2, 5.5, 0.5, [[("Guard keeps Stage 1: ", {"b": True}), "NMI 0.54 instead of 0.00."]], size=14)
footer(s, k)
notes(s, "Two of the Stage 2 changes. Jaccard is a ratio: two of three and twenty of thirty both give 0.67, "
         "although twenty shared neighbours is much stronger evidence. The motif similarity counts the shared "
         "neighbours, so pair B scores 0.95. The guard is like keeping the best checkpoint in training: on email-Eu "
         "the best round is the starting partition.")

# ================================================================ 12b. size-normalised community attractiveness (change 03, moved after motif + guard)
s, k = nxt()
header(s, "03 · Proposed method · Stage 2", "Size-Normalised Community Attractiveness")
# problem
box(s, 0.6, 1.5, 12.1, 0.62, fill=ORT)
text(s, 0.85, 1.5, 11.7, 0.62, [[("Problem.  ", {"b": True, "c": ACC}),
     "Stage 2 adds up the attraction from neighbours, so a big community always wins just for being big. "
     "Rich-get-richer: on dense graphs everything snowballs into one community."]], size=13, anchor=MID, line=1.08)
# fix: formula + plain words
box(s, 0.6, 2.25, 12.1, 1.3, fill=GRY)
text(s, 0.85, 2.35, 6, 0.25, "03  ·  SIZE-NORMALISED ATTRACTIVENESS", size=9.5, bold=True, color=ACC, spc=100)
text(s, 0.6, 2.55, 12.1, 0.45, [[("Attractiveness(i, c)  =  real attraction  −  γ × (expected attraction for a community "
     "this big)", {"i": True})]], size=20, font=HEAD, color=INK, align=C)
text(s, 0.6, 3.02, 12.1, 0.45, [[("Attractiveness(i, c)  =  Σ", {"i": True}),
     ("  A(i, j)   −   γ · ", {"i": True}), ("s", {"i": True}), ("i", {"sz": 14}), (" S", {"i": True}),
     ("c", {"sz": 14}), (" / W", {"i": True})]], size=20, font=HEAD, color=INK, align=C)
# gamma axis
ax_y = 4.17
arrow(s, 1.3, ax_y, 12.0, ax_y, color=INK, width=2, head=False)
for gx in (1.3, 12.0):
    node(s, gx, ax_y, 0.14, INK)
text(s, 0.95, ax_y - 0.5, 5.0, 0.3, [[("γ = 0", {"b": True, "f": HEAD}), ("   TPOC-LPA as published", {"c": MUTED, "sz": 11.5})]],
     size=14, color=INK)
text(s, 7.35, ax_y - 0.5, 5.0, 0.3, [[("LPAm (Barber and Clark, 2009)   ", {"c": MUTED, "sz": 11.5}), ("γ = 1", {"b": True, "f": HEAD})]],
     size=14, color=INK, align=R)
box(s, 2.9, ax_y - 0.22, 7.6, 0.44, fill=GRY)
text(s, 2.9, ax_y - 0.22, 7.6, 0.44, "we swept γ from 0.1 to 0.75: no single value works on both kinds of graph",
     size=12, italic=True, color=MUTED, align=C, anchor=MID)
# where each end helps
sides = [(0.6, ORT, ACC, "γ = 0 HELPS  ·  FEW, LARGE TRUE GROUPS",
          [("Karate", "0.84", "0.60"), ("Dolphin", "0.91", "0.79"), ("Polbooks", "0.58", "0.46")], 1),
         (7.1, BLT, BLUE, "γ = 1 HELPS  ·  MANY, WELL-SEPARATED GROUPS",
          [("email-Eu", "0.54", "0.64"), ("Football", "0.91", "0.93"), ("LFR μ = 0.7", "0.82", "0.86")], 2)]
for x, f, c, ttl, rows_, win in sides:
    box(s, x, 4.55, 5.6, 1.55, fill=f)
    text(s, x + 0.25, 4.65, 5.2, 0.25, ttl, size=9.5, bold=True, color=c, spc=100)
    text(s, x + 0.25, 4.95, 2.6, 0.25, "NMI", size=10.5, bold=True, color=MUTED)
    for j, h in enumerate(["γ = 0", "γ = 1"]):
        text(s, x + 3.2 + j * 1.1, 4.95, 1.0, 0.25, h, size=10.5, bold=True, color=MUTED, align=R)
    for r, (nm, v0, v1) in enumerate(rows_):
        yy = 5.22 + r * 0.28
        text(s, x + 0.25, yy, 2.8, 0.28, nm, size=12.5, color=TEXT)
        for j, v in enumerate([v0, v1]):
            w_ = (j + 1 == win)
            text(s, x + 3.2 + j * 1.1, yy, 1.0, 0.28, v, size=12.5, bold=w_, color=(c if w_ else TEXT), align=R)
box(s, 0.6, 6.25, 12.1, 0.62, fill=INK)
text(s, 0.9, 6.25, 11.5, 0.62, [[("So we do not tune γ.  ", {"b": True, "c": "F4A27F"}),
     ("We run both ends from the same Stage 1 partition and let the graph choose: the granularity rule, next.",
      {"c": WHITE})]], size=14, anchor=MID)
footer(s, k)
notes(s, "Change three, and the key insight of the project. Stage 2 adds up attraction, so a big community wins just "
         "for being big. We subtract the attraction a community this big would get by chance. With gamma zero this is "
         "exactly the published rule; gamma one is LPAm from 2009. Gamma zero is better where the true groups are few "
         "and large, like Karate; gamma one where they are many and well separated, like email-Eu. No value in "
         "between worked on both, so instead of tuning gamma we run both and let the granularity rule choose.")

# ================================================================ 13. granularity rule
s, k = nxt()
header(s, "03 · Proposed method · Stage 2", "The Granularity Rule: Letting the Graph Choose")
box(s, 0.6, 1.55, 12.1, 1.3, fill=GRY)
text(s, 0.85, 1.68, 6, 0.25, "04  ·  GRANULARITY RULE", size=9.5, bold=True, color=ACC, spc=100)
text(s, 0.6, 1.9, 12.1, 0.5, [[("keep the γ = 1 result  if  |L", {}), ("(1)", {"sz": 14}), ("|  ≤  1.5 × |L", {}),
     ("(0)", {"sz": 14}), ("|,   otherwise keep γ = 0", {})]], size=21, font=HEAD, italic=True, color=INK,
     align=C, anchor=MID)
text(s, 0.6, 2.45, 12.1, 0.3, [[("|L(0)|", {"b": True}), " = communities found with γ = 0 (paper's Stage 2)          ",
     ("|L(1)|", {"b": True}), " = communities found with γ = 1 (size-corrected Stage 2)"]], size=12.5, color=TEXT,
     align=C)
x0, x1, v0, v1 = 1.2, 11.2, 1.0, 2.6
def X(v): return x0 + (v - v0) / (v1 - v0) * (x1 - x0)
ay = 4.85
box(s, X(1.0), ay - 1.35, X(1.5) - X(1.0), 2.15, fill=GRT, r=0.04)
box(s, X(1.5), ay - 1.35, x1 + 0.9 - X(1.5), 2.15, fill=ORT, r=0.04)
text(s, X(1.0) + 0.15, ay - 1.27, 3.0, 0.3, "KEEP γ = 1  ·  SCALES AGREE", size=9.5, bold=True, color=GREEN, spc=80)
text(s, X(1.5) + 0.15, ay - 1.27, 5.0, 0.3, "KEEP γ = 0  ·  COARSE GROUND TRUTH", size=9.5, bold=True, color=ACC, spc=80)
arrow(s, x0, ay, x1 + 0.8, ay, color=INK, width=1.5)
for v in (1.0, 1.5, 2.0, 2.5):
    arrow(s, X(v), ay - 0.06, X(v), ay + 0.06, color=INK, width=1.25, head=False)
    text(s, X(v) - 0.4, ay + 0.1, 0.8, 0.25, f"{v:.1f}", size=10.5, color=MUTED, align=C)
arrow(s, X(1.5), ay - 1.35, X(1.5), ay + 0.8, color=INK, width=1.5, head=False, dash=True)
text(s, X(1.5) - 0.6, ay + 0.85, 1.2, 0.3, "ρ = 1.5", size=12, bold=True, color=INK, align=C)
box(s, X(1.0), ay + 0.42, X(1.2) - X(1.0), 0.16, fill=GREEN, r=0.08)
text(s, X(1.0) - 0.1, ay + 0.62, 1.6, 0.25, "LFR graphs 1.0–1.2", size=10.5, color=TEXT)
pts = [(1.09, "Football", GREEN, -1), (1.22, "Citeseer", GREEN, 1), (1.39, "Cora", GREEN, -1),
       (2.0, "Karate, Dolphin", ACC, -1), (2.3, "Polbooks", ACC, 1)]
for v, t, c, side in pts:
    node(s, X(v), ay, 0.11, c)
    yy = ay - 0.62 if side < 0 else ay - 0.92
    text(s, X(v) - 0.9, yy, 1.8, 0.25, f"{t}  {v:.2f}" if v not in (2.0,) else f"{t}  2.0", size=11, bold=True,
         color=INK, align=C)
    arrow(s, X(v), yy + 0.27, X(v), ay - 0.13, color=FAINT, width=0.75, head=False)
node(s, x1 + 0.55, ay, 0.11, ACC)
text(s, x1 - 0.2, ay - 0.62, 1.5, 0.25, "Polblogs  5.0 →", size=11, bold=True, color=INK, align=C)
text(s, 0.6, 6.4, 12.1, 0.3, "The line shows the measured ratio  |L(1)| ÷ |L(0)|  for each graph", size=11,
     italic=True, color=MUTED, align=C)
footer(s, k)
notes(s, "The granularity rule compares how many communities the two runs found. Where they roughly agree, like "
         "Football, Cora and the LFR graphs, we keep the size-normalised result. Where gamma one shatters the graph, "
         "like Karate or Polblogs, the ground truth is coarse and we keep gamma zero. No labels are used.")

# ================================================================ 14a. map-equation merge (change 05)
s, k = nxt()
header(s, "03 · Proposed method · Stage 2", "Map-Equation Merge: Joining Fragments Safely")
box(s, 0.6, 1.5, 12.1, 0.55, fill=PKT)
text(s, 0.85, 1.5, 11.7, 0.55, [[("Problem.  ", {"b": True, "c": PINK}),
     "On sparse graphs Stage 2 leaves too many small pieces: Cora ends with 214 communities for 7 classes."]],
     size=13, anchor=MID)
# left: how it works
box(s, 0.6, 2.2, 6.35, 4.7, fill=PKT)
text(s, 0.85, 2.33, 5.9, 0.25, "05  ·  MAP-EQUATION MERGE", size=9.5, bold=True, color=PINK, spc=100)
steps_ = [("1", "Merge the best modularity pair (largest ΔQ), again and again: a merge sequence."),
          ("2", "After every merge, record the map-equation code length L."),
          ("3", "Checkpoint: replay only the first k merges, where L was lowest. If L never falls, merge nothing.")]
for r, (nn, t) in enumerate(steps_):
    yy = 2.62 + r * 0.47
    node(s, 1.0, yy + 0.16, 0.14, PINK, nn, size=10)
    text(s, 1.3, yy, 5.5, 0.48, t, size=12, line=1.05)
label(s, 0.85, 4.28, 5.9, "Illustration: code length after each merge", color=MUTED)
Ls = ["10.0", "9.8", "9.7", "9.75", "9.6", "9.9", "10.3"]
cells = [["Merge", "0", "1", "2", "3", "4", "5", "6"], ["L"] + Ls]
fl = {(1, 5): GRT, (0, 5): GRT}
for j in (6, 7):
    fl[(1, j)] = GRY; fl[(0, j)] = GRY
table(s, 0.85, 4.55, [0.8] + [0.72] * 7, [cells[0], [cells[1][0]] + [(v, {"b": True, "c": GREEN}) if i == 4 else v
      for i, v in enumerate(Ls)]], size=11.5, rowh=0.32, aligns=[L] + [C] * 7, header_fill=PINK,
      fills={**{("row", 1): WHITE}, **fl}, name="Code length illustration")
text(s, 0.85, 5.25, 5.9, 0.3, "keep merges 1–4, undo 5–6", size=11, bold=True, color=GREEN)
text(s, 0.85, 5.6, 5.9, 1.3, [[("Why L can rise, then fall: ", {"b": True}), "a merge always removes 'moved to' "
     "codes but makes node names longer. If the walker rarely crossed between the two, the cost wins and L rises "
     "(merge 3). A later merge can remove many more 'moved to' codes (merge 4), so we keep the lowest point, not "
     "the first increase."]], size=11.5, line=1.08)
# right: why not modularity
box(s, 7.15, 2.2, 5.55, 4.7, fill=GRY)
label(s, 7.4, 2.33, 5.1, "Why not stop on modularity? SNAP-DBLP:", color=PINK)
rows = [["", "Communities", "NMI"], ["Before merging", "9,803", "0.7667"],
        ["ΔQ gate (our first version)", "807", ("0.6197", {"c": "C0392B", "b": True})],
        ["Map-equation stop", "9,802", ("0.7667", {"c": GREEN, "b": True})]]
table(s, 7.4, 2.65, [2.45, 1.45, 1.15], rows, size=12, rowh=0.38, aligns=[L, R, R], header_fill=PINK,
      fills={("row", i): WHITE for i in (1, 2, 3)}, name="Merge table")
text(s, 7.4, 4.35, 5.1, 0.95, "Modularity even rose (0.762 → 0.892) while NMI fell, so a modularity gate cannot "
     "notice. Its resolution limit grows with graph size.", size=12, line=1.1)
box(s, 7.4, 5.25, 5.05, 1.45, fill=WHITE)
text(s, 7.6, 5.33, 4.7, 1.3, [[("What L measures: ", {"b": True}), "the length of describing a random walk, "
     "with a 'moved to' code each time it changes community. It judges a merge by how often the walker really "
     "crosses, not by graph size."]], size=11.5, line=1.08, anchor=MID)
footer(s, k)
notes(s, "Change five. On sparse graphs Stage 2 leaves fragments, so before moving on to Stage 3 we merge them, best modularity pair first. "
         "Modularity alone keeps merging too long: on SNAP-DBLP almost ten thousand communities became 807 and "
         "accuracy fell while modularity rose. So after every merge we record the map-equation code length and, like "
         "a checkpoint, keep the merges up to the point where it was lowest. A single merge can raise the code length "
         "and a later one lower it more, so we take the lowest point, not the first increase.")

# ================================================================ 14b. synwalk boundary moves (change 06)
s, k = nxt()
header(s, "03 · Proposed method · Stage 2", "Synwalk Boundary Moves")
# ---- why we need it (example)
box(s, 0.6, 1.5, 6.0, 2.5, fill=ORT)
text(s, 0.85, 1.62, 5.6, 0.25, "06  ·  WHY BORDER NODES NEED A SECOND LOOK", size=9.5, bold=True, color=PINK, spc=100)
box(s, 0.8, 2.05, 1.45, 1.8, fill=BLT, line=BLUE, lw=1.25, shape="oval")
text(s, 0.8, 2.75, 1.45, 0.4, "A", size=18, bold=True, font=HEAD, color=BLUE, align=C)
box(s, 2.88, 2.55, 0.62, 0.8, fill=GRT, line=GREEN, lw=1.25, shape="oval")
text(s, 2.88, 2.75, 0.62, 0.4, "B", size=16, bold=True, font=HEAD, color=GREEN, align=C)
xx, xy = 2.55, 2.95
for px, py in [(2.13, 2.4), (2.23, 2.78), (2.23, 3.12), (2.13, 3.5)]:
    arrow(s, xx, xy, px, py, color=BLUE, width=1.25, head=False)
for px, py in [(2.96, 2.75), (2.9, 2.95), (2.96, 3.15)]:
    arrow(s, xx, xy, px, py, color=GREEN, width=1.25, head=False)
node(s, xx, xy, 0.13, ACC, "x", size=10)
text(s, 3.7, 2.0, 2.75, 1.95, [{"r": t, "bullet": True, "bc": PINK, "after": 3} for t in [
     "x has 4 links into A and 3 into B.",
     "A is big and loose (500 nodes); B is small and tight (8 nodes).",
     "Stage 2: 4 > 3, so x joins A and stays there.",
     "But 3 links into a tight group of 8 is stronger evidence: x belongs with B."]], size=11, line=1.03)
# ---- move rule
box(s, 0.6, 4.15, 6.0, 2.75, fill=PKT)
text(s, 0.85, 4.27, 5.6, 0.25, "MOVE RULE  ·  AFTER THE MERGE, IN NI ORDER", size=9.5, bold=True,
     color=PINK, spc=100)
for r, t in enumerate(["Try moving the node to each neighbouring community.",
                       "Compute how J would change. Only the community it leaves and the one it joins change, "
                       "so this is fast.",
                       "Move it only if J rises. If several moves raise J, take the largest rise."]):
    yy = 4.65 + r * 0.72
    node(s, 1.0, yy + 0.17, 0.15, PINK, str(r + 1), size=10)
    text(s, 1.32, yy, 5.1, 0.68, t, size=12.5, line=1.06)
# ---- Synwalk score J
box(s, 6.8, 1.5, 5.9, 2.5, fill=GRY)
text(s, 7.05, 1.62, 5.4, 0.25, "SYNWALK SCORE J", size=9.5, bold=True, color=PINK, spc=100)
text(s, 7.05, 1.95, 5.45, 1.65, [{"r": t, "bullet": True, "bc": PINK, "after": 4} for t in [
     "A tight community, where the walker stays inside far more than chance, scores high.",
     "A loose community, where the walker stays inside only about as often as chance, scores near 0.",
     "J = the sum of these scores over all communities. Higher J = better communities overall."]],
     size=12, line=1.05)
text(s, 7.05, 3.65, 5.4, 0.25, "Toth, Helic and Geiger, 2022", size=9.5, italic=True, color=MUTED)
# ---- second opinion (gate)
box(s, 6.8, 4.15, 5.9, 2.75, fill=PKT)
text(s, 7.05, 4.27, 5.4, 0.25, "SECOND OPINION", size=9.5, bold=True, color=PINK, spc=100)
b1 = box(s, 7.05, 4.72, 2.0, 0.62, fill=WHITE, line=PINK, lw=1.25)
shape_text(b1, "Moves raise J", size=12, bold=True, color=INK)
b2 = box(s, 9.5, 4.55, 2.9, 0.96, fill=WHITE, line=PINK, lw=1.25, shape="diamond")
shape_text(b2, ["Regularised", "L lower?"], size=10.5, bold=True, color=INK, margin=0.1)
arrow(s, 9.05, 5.03, 9.5, 5.03, color=PINK, width=1.75)
text(s, 9.45, 5.52, 1.4, 0.28, "yes: keep all", size=11, bold=True, color=GREEN)
text(s, 11.0, 5.52, 1.45, 0.28, "no: undo all", size=11, bold=True, color="C0392B", align=R)
text(s, 7.05, 5.9, 5.45, 0.95, "We use it as a second opinion: a pass of Synwalk moves is kept only if the "
     "regularised code length also goes down. Without it, one move cost Karate 0.16 NMI.", size=12, line=1.08)
footer(s, k)
notes(s, "Change six. Stage 2 decides with a raw sum, so a node with four links into a big loose community and "
         "three into a small tight one joins the big one. At the end of Stage 2, after the merge and before Stage 3, we revisit nodes and move one "
         "only if the Synwalk score rises: that score rewards communities that trap a random walker far more than "
         "chance. The regularised map equation is a second opinion; if it does not agree, the whole pass is undone.")

# ================================================================ 15. worked example
s, k = nxt()
header(s, "03 · Proposed method · Worked example", "Stage 2 on a 16-Node Graph")
text(s, 0.6, 1.42, 12.1, 0.35, "Three planted communities: nodes 1–7, 8–12 and 13–16. Every number is output of our "
     "implementation.", size=12, italic=True, color=MUTED)
picture(s, os.path.join(IMG, "stage2_full.png"), 0.6, 1.85, h=5.05, name="Worked example Stage 2",
        descr="Six panels: (a) Stage 1, 6 communities; (b) plain-sum run, 2 communities, rejected; (c) size-normalised "
              "run, 5 communities, kept; (d) after the merge, 4 communities; (e) Synwalk move of node 13; "
              "(f) Synwalk move of node 6, the planted partition")
cards = [("(b) PUBLISHED RULE  γ = 0", "Node 2's community swallows 13–16. Q falls 0.304 → 0.299, so the guard "
          "keeps (a).", ACC, ORT),
         ("(c) SIZE-NORMALISED  γ = 1", "5 communities, Q 0.389. Since 5 ≤ 1.5 × 6, the granularity rule keeps it.",
          GREEN, GRT),
         ("(d) MAP-EQUATION MERGE", "Joins the two halves of 8–12: L 3.545 → 3.491 bits.", PINK, PKT),
         ("(e, f) SYNWALK MOVES", "Nodes 13 and 6 move. J 0.408 → 0.434 and regularised L 4.408 → 4.313: kept. "
          "Result: the planted partition, NMI 1.000.", PINK, PKT)]
for i, (t, d, c, f) in enumerate(cards):
    y = 1.85 + i * 1.29
    box(s, 9.42, y, 3.28, 1.19, fill=f)
    text(s, 9.6, y + 0.1, 3.0, 0.25, t, size=9, bold=True, color=c, spc=60)
    text(s, 9.6, y + 0.36, 3.0, 0.8, d, size=10.5, line=1.05)
footer(s, k)
notes(s, "Here is Stage 2 on the small example, read clockwise from the top left. The published rule merges the "
         "group 13 to 16 into node 2's community, the size effect in miniature, and the guard rejects it because "
         "modularity drops. The size-normalised run keeps the groups apart and the granularity rule keeps it. The "
         "map-equation merge then joins the two halves of 8 to 12, and the Synwalk moves fix nodes 13 and 6. The "
         "regularised code length falls, so the moves are kept, and we end with exactly the planted communities.")

# ================================================================ 16. protocol
s, k = nxt()
header(s, "04 · Evaluation", "Three Sets of Graphs, Kept Apart")
cols = [("DEVELOPMENT", "Used to design and tune", BLUE, BLT,
         ["Karate, Dolphin, Football, Polbooks", "Polblogs, email-Eu, Cora, Citeseer", "Amazon Photo",
          "LFR, n = 1000, seeds 1–5"]),
        ("HELD-OUT", "Not looked at during design", ACC, ORT,
         ["72 LFR variants: new seeds, n = 5000 and 10000, coarse and 150-node graphs",
          "Amazon Computers, Coauthor-CS, Coauthor-Physics"]),
        ("FRESH", "Fetched last, run once", GREEN, GRT,
         ["Cora-ML, Pubmed, DBLP-authors", "Later: LastFM-Asia, WikiCS and five new LFR seeds"])]
for i, (t, sub, c, f, its) in enumerate(cols):
    x = 0.6 + i * 4.1
    box(s, x, 1.6, 3.85, 3.55, fill=f)
    text(s, x + 0.25, 1.78, 3.4, 0.3, t, size=11, bold=True, color=c, spc=120)
    text(s, x + 0.25, 2.12, 3.4, 0.35, sub, size=15, bold=True, color=INK)
    text(s, x + 0.25, 2.62, 3.4, 2.4, [{"r": it, "bullet": True, "bc": c, "after": 5} for it in its], size=12.5,
         line=1.08)
    if i < 2:
        arrow(s, x + 3.88, 3.37, x + 4.07, 3.37, color=MUTED, width=2)
box(s, 0.6, 5.4, 12.1, 1.45, fill=INK)
text(s, 0.95, 5.55, 11.4, 0.3, "ADOPTION RULE, FIXED BEFORE TESTING", size=10, bold=True, color="F4A27F", spc=120)
text(s, 0.95, 5.88, 11.4, 0.9, "A change may become a default only if no held-out real network loses more than "
     "0.005 NMI.", size=18, color=WHITE, font=HEAD)
footer(s, k)
notes(s, "We kept three sets of graphs apart. Design happened only on the development graphs. The held-out graphs "
         "were run once the design was frozen, and the fresh graphs were downloaded at the very end. We also wrote "
         "down the adoption rule before testing, so we could not move the goalposts.")

# ================================================================ 17. experiments
s, k = nxt()
header(s, "04 · Evaluation", "Experiments We Ran")
rows = [["Experiment", "What it tests", "Graphs"],
        ["Reproduction", "Our TPOC-LPA against the paper's own numbers", "3 real + 30 LFR"],
        ["Real networks", "Seven methods, same graphs, same metric code", "11 real"],
        ["LFR benchmarks", "The six settings N1–N6 of the base paper", "30 LFR"],
        ["Ablation", "Each modification added in turn", "5 real + 30 LFR"],
        ["Held-out and fresh", "SN Stage 2 against TPOC-LPA, never tuned on", "75 LFR + 8 real"],
        ["Merge study", "ΔQ stop against map-equation stop", "8 real + sparse LFR"],
        ["Overlap", "LFK-NMI, NMI_max, Omega against SLPA", "84 LFR (R1–R6)"],
        ["Extended modularity", "EQ against SLPA, no ground truth needed", "12 real"],
        ["Running time", "N from 400 to 25,600, doubling", "7 sizes × 9 methods"],
        ["LLM correction stage", "Qwen2.5-3B / 7B and Qwen3-8B on a Kaggle GPU", "3 real with node text"]]
table(s, 0.6, 1.55, [2.7, 5.6, 2.5], rows, size=12, rowh=0.385, aligns=[L, L, L], head_size=12,
      bold_cells={(i, 0) for i in range(1, 11)}, name="Experiments table")
box(s, 11.6, 1.55, 1.1, 4.24, fill=GRY)
text(s, 11.6, 1.75, 1.1, 0.6, "28", size=30, bold=True, font=HEAD, color=ACC, align=C)
text(s, 11.6, 2.4, 1.1, 0.5, ["real", "networks"], size=10.5, color=TEXT, align=C)
text(s, 11.6, 3.25, 1.1, 0.6, "196", size=30, bold=True, font=HEAD, color=BLUE, align=C)
text(s, 11.6, 3.9, 1.1, 0.5, ["LFR", "graphs"], size=10.5, color=TEXT, align=C)
text(s, 11.6, 4.75, 1.1, 0.6, "7", size=30, bold=True, font=HEAD, color=GREEN, align=C)
text(s, 11.6, 5.3, 1.1, 0.4, "methods", size=10.5, color=TEXT, align=C)
text(s, 0.6, 6.05, 12.1, 0.9, [[("Baselines: ", {"b": True}), "Fastgreedy, LPA, Louvain, Walktrap (igraph), Infomap, "
     "and SLPA for overlap.   ", ("Metrics: ", {"b": True}), "NMI with arithmetic normalisation, modularity Q, LFK-NMI, "
     "NMI_max, Omega, EQ, wall-clock time. Random baselines are averaged over 10 runs (3 on SNAP and LFR)."]],
     size=12, line=1.12)
footer(s, k)
notes(s, "This is everything we ran. The important part is that every method was run by us on the same graphs "
         "with the same metric code, so the comparisons are fair, even where we could not match the paper's setup.")

# ================================================================ 18. reproduction
s, k = nxt()
header(s, "05 · Results · Reproduction", "Reproducing TPOC-LPA")
rows = [["Network (NMI)", "Published", "Ours"], ["Karate", "1.0000", "0.8372"], ["Dolphin", "0.9053", "0.9053"],
        ["Football", "0.9146", "0.9095"], ["N1  (n = 1000, μ = 0.1)", "1.0000", "0.9942"],
        ["N2  (n = 1000, μ = 0.6)", "0.9869", "0.9317"], ["N3  (n = 5000, μ = 0.1)", "1.0000", "1.0000"],
        ["N4  (n = 5000, μ = 0.6)", "0.9974", "0.9812"], ["N5  (n = 10000, μ = 0.1)", "1.0000", "1.0000"],
        ["N6  (n = 10000, μ = 0.6)", "0.9935", "0.9758"]]
table(s, 0.6, 1.6, [3.1, 1.45, 1.45], rows, size=12.5, rowh=0.47, aligns=[L, R, R],
      fills={(2, 2): GRT, (2, 1): GRT}, name="Reproduction table")
cards = [("DOLPHIN MATCHES EXACTLY", "0.9053, and Football is within 0.005. The paper's worked-example values for "
          "CTS, attractiveness and WAS all reproduce.", GREEN, GRT),
         ("KARATE: ONE NODE", "Node 8 has three links to the other faction and two to its own, so any structural rule "
          "misplaces it. The paper's own plain LPA also scores 0.8372.", BLUE, BLT),
         ("WHAT COULD NOT BE MATCHED", "The paper's NMI normalisation (0.7069 vs 0.5646 for the same Fastgreedy "
          "partition) and its SNAP subsets. So we compare only methods we ran ourselves.", ACC, ORT)]
for i, (t, d, c, f) in enumerate(cards):
    y = 1.6 + i * 1.75
    box(s, 6.95, y, 5.75, 1.55, fill=f)
    text(s, 7.2, y + 0.16, 5.3, 0.25, t, size=9.5, bold=True, color=c, spc=100)
    text(s, 7.2, y + 0.45, 5.3, 1.05, d, size=12.5, line=1.1)
footer(s, k)
notes(s, "Before changing anything we reproduced the paper. Dolphin matches exactly and the worked examples in the "
         "paper all check out. Karate is off because of one node that no structural rule can place correctly. We "
         "could not reproduce the paper's NMI normalisation, so from here on we only compare methods we ran ourselves.")

# ================================================================ 19. headline (dark)
s, k = nxt(INK)
header(s, "05 · Results · Headline", "The Collapse Is Gone", dark=True)
for i, (t, a, b, d) in enumerate([("EMAIL-EU-CORE", "0.00", "0.67", "NMI, published Stage 2 → SN-LPA"),
                                  ("LFR, μ = 0.7", "0.05", "0.89", "mean NMI over 15 graphs")]):
    x = 0.6 + i * 6.15
    box(s, x, 1.65, 5.95, 2.45, fill="243044")
    text(s, x + 0.35, 1.85, 5.3, 0.3, t, size=10.5, bold=True, color="F4A27F", spc=120)
    text(s, x + 0.35, 2.25, 5.3, 1.1, [[(a, {"c": "8C96A6"}), ("  →  ", {"c": "8C96A6", "sz": 34}), (b, {"c": WHITE})]],
         size=52, bold=True, font=HEAD)
    text(s, x + 0.35, 3.5, 5.3, 0.4, d, size=13, color="C3CAD4")
for i, (big, d) in enumerate([("2.00", "mean NMI rank on 11 real networks, best of 7 methods (next: 4.09)"),
                              ("0.7031", "mean NMI on real networks (Infomap 0.6585, TPOC-LPA 0.6258)"),
                              ("0.9941", "mean NMI on the six LFR settings (Infomap 0.9905)")]):
    x = 0.6 + i * 4.1
    box(s, x, 4.35, 3.85, 2.25, fill="243044")
    text(s, x + 0.3, 4.55, 3.3, 0.8, big, size=38, bold=True, font=HEAD, color="F4A27F")
    text(s, x + 0.3, 5.45, 3.3, 1.0, d, size=13, color="D5DAE1", line=1.12)
footer(s, k, dark=True)
notes(s, "The headline. The two collapses are gone: email-Eu goes from zero to 0.67, and the strongly mixed LFR "
         "graphs from 0.05 to 0.89. Across the 11 real networks SN-LPA has the best mean rank of all seven methods, "
         "and it has the best mean NMI on the paper's LFR settings too.")

# ================================================================ 20. real networks chart
s, k = nxt()
header(s, "05 · Results · Real networks", "NMI on 11 Real Networks")
nets = ["Karate", "Dolphin", "Football", "Polbooks", "Polblogs", "email-Eu", "Cora", "Citeseer", "Amazon*",
        "Youtube*", "DBLP*"]
tp = [.8372, .9053, .9095, .5156, .7094, 0.0, .4192, .3465, .9586, .5195, .7626]
inf = [.5805, .8993, .8683, .5437, .5270, .5873, .4166, .3386, .9710, .7486, .7631]
sn = [.8372, .9495, .9242, .5672, .7107, .6677, .4192, .3438, .9731, .5745, .7676]
cd = CategoryChartData(); cd.categories = nets
cd.add_series("TPOC-LPA (our re-implementation)", tp); cd.add_series("Infomap", inf); cd.add_series("SN-LPA (ours)", sn)
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.5), Inches(1.5), Inches(8.6), Inches(5.0), cd)
gf.name = "Real networks chart"
ch = gf.chart; ch.font.size = Pt(10.5); ch.font.name = BODY; ch.font.color.rgb = rgb(TEXT)
ch.has_legend = True; ch.legend.position = XL_LEGEND_POSITION.TOP; ch.legend.include_in_layout = False
ch.legend.font.size = Pt(11)
pl = ch.plots[0]; pl.gap_width = 55; pl.overlap = -5
for ser, col in zip(pl.series, [C_TPOC, C_INFO, C_SN]):
    ser.format.fill.solid(); ser.format.fill.fore_color.rgb = rgb(col)
va = ch.value_axis; va.maximum_scale = 1.0; va.minimum_scale = 0; va.major_unit = 0.2
va.has_major_gridlines = True; va.major_gridlines.format.line.color.rgb = rgb("E4E6EA")
va.format.line.fill.background(); va.tick_labels.font.size = Pt(10.5); va.tick_labels.number_format = '0.0'
va.tick_labels.number_format_is_linked = False
va.has_title = True; va.axis_title.text_frame.text = "NMI"
va.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(11)
va.axis_title.text_frame.paragraphs[0].runs[0].font.bold = True
ca = ch.category_axis; ca.tick_labels.font.size = Pt(9); ca.format.line.color.rgb = rgb(LINE)
ca._element.append(parse_xml('<c:tickLblSkip xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart" val="1"/>'))
text(s, 0.6, 6.62, 8.4, 0.3, "* SNAP ground-truth graphs (our induced subgraphs)", size=10, italic=True, color=MUTED)
cards = [("0.7031", "mean NMI, highest of all seven methods", ACC),
         ("2.00", "mean NMI rank; Infomap and Walktrap 4.09, TPOC-LPA 4.18", ACC),
         ("Not everywhere", "Fastgreedy wins Cora, Louvain SNAP-Amazon, and Infomap SNAP-Youtube by a wide margin "
          "(0.7486 vs 0.5745).", BLUE)]
for i, (big, d, c) in enumerate(cards):
    y = 1.6 + i * 1.75
    box(s, 9.35, y, 3.35, 1.55, fill=GRY)
    text(s, 9.6, y + 0.15, 2.9, 0.55, big, size=(26 if i < 2 else 17), bold=True, font=HEAD, color=c)
    text(s, 9.6, y + (0.72 if i < 2 else 0.55), 2.95, 0.9, d, size=11.5, line=1.08)
footer(s, k)
notes(s, "Per network: blue is the baseline, green Infomap, orange ours. The biggest jump is email-Eu, where the "
         "baseline has no bar at all. SN-LPA is never far below the baseline. It does not win everywhere; SNAP-Youtube "
         "is the clearest case, and we come back to it under limitations.")

# ================================================================ 21. LFR table
s, k = nxt()
header(s, "05 · Results · Synthetic benchmarks", "LFR Benchmarks of the Base Paper")
hdr = ["Setting (NMI)", "FG", "LPA", "Louvain", "Walktrap", "Infomap", "TPOC-LPA", "SN-LPA"]
data = [["N1  (1000, μ 0.1)", .8098, .9880, .9872, .9969, .9951, .9942, .9995],
        ["N2  (1000, μ 0.6)", .4749, .4245, .9184, .9560, .9637, .9317, .9815],
        ["N3  (5000, μ 0.1)", .9013, 1.0, .9956, 1.0, 1.0, 1.0, 1.0],
        ["N4  (5000, μ 0.6)", .3879, .9828, .9110, .9598, .9945, .9812, .9940],
        ["N5  (10000, μ 0.1)", .8921, 1.0, .9864, 1.0, .9999, 1.0, 1.0],
        ["N6  (10000, μ 0.6)", .3825, .9773, .9101, .9178, .9900, .9758, .9895],
        ["Mean", .6414, .8954, .9515, .9718, .9905, .9805, .9941]]
rows = [hdr]
bold = set()
fills = {}
for i, r in enumerate(data, start=1):
    best = max(r[1:])
    row = [r[0]]
    for j, v in enumerate(r[1:], start=1):
        row.append(f"{v:.4f}")
        if abs(v - best) < 1e-9:
            bold.add((i, j))
    rows.append(row)
for i in range(1, 8):
    fills[(i, 7)] = ORT
fills[("row", 7)] = GRY
table(s, 0.6, 1.6, [2.35] + [1.39] * 7, rows, size=12.5, rowh=0.5, aligns=[L] + [R] * 7, fills=fills,
      bold_cells=bold | {(7, 0)}, name="LFR table")
cards = [("Best mean, best mean rank", "SN-LPA 0.9941 and rank 1.33. Infomap is 0.0005 higher on N4 and N6, within "
          "seed noise.", ACC, ORT),
         ("Closes most of the gap at μ = 0.6", "N2: 0.9317 → 0.9815, against 0.9869 published. N4 and N6 within 0.004 "
          "of the published values.", BLUE, BLT)]
for i, (t, d, c, f) in enumerate(cards):
    x = 0.6 + i * 6.15
    box(s, x, 5.75, 5.95, 1.15, fill=f)
    text(s, x + 0.25, 5.87, 5.5, 0.3, t, size=13.5, bold=True, color=INK)
    text(s, x + 0.25, 6.2, 5.5, 0.7, d, size=12, line=1.08)
footer(s, k)
notes(s, "On the six LFR settings from the base paper, everything is close at low mixing. At mixing 0.6 our version "
         "gets most of the way to the published numbers. Bold is the best value in each row; the orange column is "
         "SN-LPA.")

# ================================================================ 22. ablation
s, k = nxt()
header(s, "05 · Results · Ablation", "Which Parts Do the Work")
cfg = ["TPOC-LPA", "+ guard", "+ motif + guard", "SN Stage 2", "+ moves (Synwalk)"]
cd = CategoryChartData(); cd.categories = cfg
cd.add_series("email-Eu", (0.0, .5415, .5415, .6381, .6717))
cd.add_series("LFR μ = 0.6", (.9311, .9310, .9444, .9637, .9830))
cd.add_series("LFR μ = 0.7", (.0513, .7318, .8162, .8534, .8917))
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.5), Inches(1.5), Inches(8.4), Inches(5.4), cd)
gf.name = "Ablation chart"
ch = gf.chart; ch.font.size = Pt(10.5); ch.font.name = BODY; ch.font.color.rgb = rgb(TEXT)
ch.has_legend = True; ch.legend.position = XL_LEGEND_POSITION.TOP; ch.legend.include_in_layout = False
ch.legend.font.size = Pt(11)
pl = ch.plots[0]; pl.gap_width = 60; pl.overlap = -5
pl.has_data_labels = True; dl = pl.data_labels; dl.number_format = '0.00'; dl.number_format_is_linked = False
dl.position = XL_LABEL_POSITION.OUTSIDE_END; dl.font.size = Pt(9.5); dl.font.color.rgb = rgb(TEXT)
for ser, col in zip(pl.series, ["6A4CE2", "008A17", "EE7FAC"]):
    ser.format.fill.solid(); ser.format.fill.fore_color.rgb = rgb(col)
va = ch.value_axis; va.maximum_scale = 1.1; va.minimum_scale = 0; va.major_unit = 0.2
va.has_major_gridlines = True; va.major_gridlines.format.line.color.rgb = rgb("E4E6EA")
va.format.line.fill.background(); va.tick_labels.font.size = Pt(10.5); va.tick_labels.number_format = '0.0'
va.tick_labels.number_format_is_linked = False
va.has_title = True; va.axis_title.text_frame.text = "NMI"
va.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(11)
va.axis_title.text_frame.paragraphs[0].runs[0].font.bold = True
ca = ch.category_axis; ca.tick_labels.font.size = Pt(11); ca.format.line.color.rgb = rgb(LINE)
cards = [("Guard", "Stops the collapse: email-Eu 0 → 0.54, LFR μ 0.7 0.05 → 0.73. It cannot beat the best round."),
         ("Motif similarity", "+0.01 to +0.08 at high mixing, +0.06 on Polbooks."),
         ("γ = 1 + granularity rule", "Biggest jump on email-Eu and LFR. γ = 1 alone fragments Karate (0.60); the "
          "rule keeps 0.84."),
         ("Synwalk moves", "A second, smaller gain at high mixing; beats the map-equation score.")]
for i, (t, d) in enumerate(cards):
    y = 1.6 + i * 1.33
    box(s, 9.15, y, 3.55, 1.18, fill=GRY)
    text(s, 9.35, y + 0.12, 3.2, 0.3, t, size=12.5, bold=True, color=INK)
    text(s, 9.35, y + 0.42, 3.2, 0.75, d, size=11, line=1.05)
footer(s, k)
notes(s, "Adding the changes one at a time on the graphs where the baseline does worst. The guard alone already stops "
         "the collapse. Each later step adds a bit more. The granularity rule matters because the size-normalised "
         "gain on its own breaks Karate; the rule catches that.")

# ================================================================ 23. held-out
s, k = nxt()
header(s, "05 · Results · Held-out graphs", "On Graphs We Never Tuned On")
label(s, 0.6, 1.55, 6, "72 held-out LFR graphs: NMI, SN Stage 2 against TPOC-LPA")
tot = 72; xs0, wbar = 0.6, 5.9
segs = [(62, "62 better", GREEN), (4, "4", FAINT), (6, "6", "C0392B")]
xx = xs0
for v, t, c in segs:
    ww = wbar * v / tot
    b = box(s, xx, 1.9, ww - 0.03, 0.62, fill=c, r=0.03)
    shape_text(b, t, size=13, bold=True, color=WHITE, margin=0.02)
    xx += ww
text(s, 0.6, 2.58, 5.9, 0.3, "better  ·  tie  ·  worse.  The 6 losses: four 150-node graphs, two with few large "
     "communities.", size=11, color=MUTED)
rows = [["Family (mean NMI)", "Graphs", "TPOC-LPA", "SN Stage 2", "W / T / L"],
        ["LFR n = 1000, μ 0.5–0.7", "30", "0.6647", "0.9367", "30 / 0 / 0"],
        ["LFR n = 5000, μ 0.5–0.7", "9", "0.9626", "0.9749", "9 / 0 / 0"],
        ["LFR n = 10000, μ 0.5–0.7", "9", "0.9731", "0.9809", "9 / 0 / 0"],
        ["Coarse LFR, n = 1000", "12", "0.6623", "0.8278", "6 / 4 / 2"],
        ["Small LFR, n = 150", "12", "0.3894", "0.4578", "8 / 0 / 4"]]
table(s, 0.6, 3.05, [2.45, 0.75, 0.95, 1.0, 0.95], rows, size=11.5, rowh=0.42, aligns=[L, R, R, R, R],
      head_size=11, name="Held-out table")
label(s, 6.95, 1.55, 5.8, "Real held-out (H) and fresh (F) graphs: NMI change")
names = ["Amazon Computers (H)", "Cora-ML (F)", "DBLP-authors (F)", "Pubmed (F)", "Coauthor-CS (H)",
         "Coauthor-Physics (H)"]
vals = [0.1560, 0.0039, 0.0029, -0.0054, -0.0105, -0.0959]
zx = 10.0; scale = 2.0 / 0.16
for jj, (nm, v) in enumerate(zip(names, vals)):
    yy = 1.95 + jj * 0.55
    text(s, 6.95, yy, 1.75, 0.4, nm, size=11, anchor=MID, align=R)
    wbar = max(abs(v) * scale, 0.04)
    xb = zx if v > 0 else zx - wbar
    box(s, xb, yy + 0.07, wbar, 0.26, fill=(GREEN if v > 0 else "C0392B"), r=0.02)
    lab = f"{v:+.3f}".replace("-", "−")
    if wbar > 0.9:
        text(s, xb, yy, wbar, 0.4, lab, size=11, bold=True, color=WHITE, anchor=MID, align=C)
    elif v > 0:
        text(s, zx + wbar + 0.08, yy, 0.8, 0.4, lab, size=11, bold=True, color=INK, anchor=MID)
    else:
        text(s, zx - wbar - 0.88, yy, 0.8, 0.4, lab, size=11, bold=True, color=INK, anchor=MID, align=R)
arrow(s, zx, 1.9, zx, 5.25, color=MUTED, width=1, head=False)
box(s, 6.95, 5.45, 5.75, 1.45, fill=ORT)
text(s, 7.2, 5.55, 5.3, 1.3, [[("Mixed on real graphs. ", {"b": True}), "Three fail our own adoption rule, so the "
     "changes stay opt-in. On the second fresh set, WikiCS shows the collapse again (TPOC-LPA 0.156) and SN Stage 2 "
     "fixes it (0.411)."]], size=12, line=1.1, anchor=MID)
footer(s, k)
notes(s, "This is the honest test. On 72 synthetic graphs we never looked at, we win 62 and lose 6. On the real "
         "held-out graphs the picture is mixed: a big gain on Amazon Computers, small ones elsewhere, and a clear loss "
         "on Coauthor-Physics. By the rule we wrote down in advance, that means the changes stay optional.")

# ================================================================ 24. merging
s, k = nxt()
header(s, "05 · Results · Merging", "Modularity versus the Map Equation")
rows = [["Graph (NMI)", "No merge", "ΔQ merge", "Map-equation merge"],
        ["Cora", "0.4217", ("0.4763", {"b": True}), "0.4251"],
        ["Citeseer", "0.3470", "0.3444", ("0.3490", {"b": True})],
        ["Amazon Computers (H)", "0.4876", ("0.5218", {"b": True}), "0.5131"],
        ["Coauthor-CS (H)", "0.4398", ("0.5502", {"b": True}), "0.4402"],
        ["SNAP-Amazon", "0.9610", ("0.9824", {"b": True}), "0.9734"],
        ["SNAP-DBLP", ("0.7667", {"b": True}), ("0.6197", {"c": "C0392B", "b": True}), ("0.7667", {"b": True})],
        ["Coarse LFR, μ = 0.6 (H, 4)", "0.4948", "0.5102", ("0.5632", {"b": True})],
        ["Small LFR, μ = 0.2 (H, 6)", "0.7059", "0.7059", ("0.7563", {"b": True})],
        ["Sparse LFR, μ = 0.2 (3)", "0.8695", ("0.7441", {"c": "C0392B", "b": True}), ("0.8740", {"b": True})],
        ["Sparse LFR (change)", "–", ("−0.12 to −0.23", {"c": "C0392B", "b": True}), "−0.008 to +0.005"],
        ["72 held-out LFR (mean NMI)", "0.7814", "0.7998", "0.7898"]]
table(s, 0.6, 1.6, [2.75, 1.3, 1.6, 2.0], rows, size=12, rowh=0.42, aligns=[L, R, R, R],
      fills={(i, 3): ORT for i in range(1, 12)}, name="Merge comparison table")
cards = [("Modularity merge looked great", "on the development graphs and on three held-out graphs.", BLUE, BLT),
         ("Then it destroyed SNAP-DBLP", "9,803 → 807 communities, NMI −0.147, while modularity rose 0.762 → 0.892. "
          "Sparse LFR lost 0.12–0.23.", "C0392B", ORT),
         ("We chose the safe stop", "The map-equation stop gives back some gains (Cora, Coauthor), wins on coarse and "
          "small LFR, and its worst case is −0.008.", GREEN, GRT)]
for i, (t, d, c, f) in enumerate(cards):
    y = 1.6 + i * 1.78
    box(s, 8.95, y, 3.75, 1.6, fill=f)
    text(s, 9.2, y + 0.15, 3.35, 0.3, t, size=13, bold=True, color=c)
    text(s, 9.2, y + 0.5, 3.35, 1.05, d, size=11.5, line=1.08)
footer(s, k)
notes(s, "This was our most instructive mistake. The modularity merge looked like a clear win until SNAP-DBLP. Our "
         "reading is that its gains on Cora and Coauthor came from the resolution limit happening to match coarse "
         "labels. We picked the map-equation stop because its worst case is small, even though it gives some of those "
         "gains back.")

# ================================================================ 25. overlap + EQ
s, k = nxt()
header(s, "05 · Results · Overlap", "Overlapping Communities and Extended Modularity")
label(s, 0.6, 1.55, 6, "Overlapping LFR, R1–R6 (84 graphs), mean")
rows = [["Metric", "SLPA", "TPOC-LPA", "SN-LPA"], ["LFK-NMI", "0.7578", "0.7600", ("0.7673", {"b": True})],
        ["NMI_max", "0.7281", "0.7041", ("0.7366", {"b": True})], ["Omega", ("0.7571", {"b": True}), "0.6436", "0.7418"]]
table(s, 0.6, 1.9, [1.75, 1.35, 1.45, 1.35], rows, size=13, rowh=0.46, aligns=[L, R, R, R],
      fills={(i, 3): ORT for i in range(1, 4)}, name="Overlap table")
text(s, 0.6, 3.95, 5.9, 1.4, [{"r": "Wins R1–R4 on LFK-NMI; loses R5 and R6 (10,000 nodes) to SLPA.", "bullet": True,
     "bc": ACC, "after": 4},
     {"r": "SLPA's threshold is tuned per graph with the labels, which favours it.", "bullet": True, "bc": ACC,
      "after": 4},
     {"r": "Given our Stage 2, a perfect Stage 3 would reach 0.84–0.98: most of the loss is in Stage 3.",
      "bullet": True, "bc": ACC}], size=12.5, line=1.08)
label(s, 6.95, 1.55, 5.8, "Extended modularity EQ, 12 real networks")
stats = [("5 / 12", "networks where SN-LPA has the best EQ (SLPA 7, tuned on EQ itself)", ACC),
         ("9 / 12", "networks where SN-LPA improves on TPOC-LPA", GREEN),
         ("0.5920", "mean EQ, against 0.5750 for TPOC-LPA and 0.6013 for SLPA", BLUE)]
for i, (big, d, c) in enumerate(stats):
    y = 1.9 + i * 1.2
    box(s, 6.95, y, 5.75, 1.05, fill=GRY)
    text(s, 7.2, y, 1.65, 1.05, big, size=24, bold=True, font=HEAD, color=c, anchor=MID)
    text(s, 8.9, y, 3.65, 1.05, d, size=12, anchor=MID, line=1.08)
box(s, 0.6, 5.65, 12.1, 1.2, fill=ORT)
text(s, 0.85, 5.65, 11.6, 1.2, [[("Stage 3 also misjudges the overlap rate on real graphs. ", {"b": True}),
     "On SNAP-Amazon 81% of nodes truly overlap and WAS flags 4.0%; on SNAP-DBLP 15% overlap and WAS flags 24.7%. "
     "A fixed β cannot fit both: this is future work."]], size=12.5, line=1.1, anchor=MID)
footer(s, k)
notes(s, "For overlap, we kept the paper's Stage 3 on top of our Stage 2. SN-LPA has the best mean LFK-NMI and "
         "NMI max, but SLPA wins the two biggest families. When we broke the loss down, most of it sits in Stage 3, "
         "which we did not change. That is where we would go next.")

# ================================================================ 26. running time
s, k = nxt()
header(s, "05 · Results · Speed", "Running Time")
picture(s, os.path.join(IMG, "runtime.png"), 0.6, 1.75, w=8.25, name="Running time chart",
        descr="Log-log plot of running time against number of nodes for published TPOC-LPA, SLPA, SN-LPA, our TPOC-LPA and Infomap")
text(s, 0.6, 6.45, 8.25, 0.4, "Median of 3 runs on the same overlapping LFR graphs, log–log axes. A steeper line grows "
     "faster.", size=11, italic=True, color=MUTED)
cards = [("5.87 s", "at N = 25,600: 24% more than our TPOC-LPA (4.72 s), less than SLPA (7.09 s)", ACC),
         ("62%", "of the time is Stage 1 at the largest size, because CTS is recomputed for every candidate", BLUE),
         ("Pure Python", "against C and C++ for the igraph and Infomap baselines: most of the gap is language", MUTED)]
for i, (big, d, c) in enumerate(cards):
    y = 1.6 + i * 1.78
    box(s, 9.1, y, 3.6, 1.6, fill=GRY)
    text(s, 9.35, y + 0.15, 3.2, 0.55, big, size=24 if i < 2 else 18, bold=True, font=HEAD, color=c)
    text(s, 9.35, y + 0.72, 3.15, 0.85, d, size=11.5, line=1.08)
footer(s, k)
notes(s, "On running time, all six changes together add about a quarter on top of our baseline. Most of the time "
         "goes to Stage 1, which is the paper's own step, not ours; an incremental CTS update would fix it. The C "
         "libraries are much faster, but that is mostly the language.")

# ================================================================ 28. limits
s, k = nxt()
header(s, "05 · Results · Honest limits", "Limits and Open Problems")
lims = [("Stage 2: too few communities on SNAP-Youtube", "Truth has 4,447 communities. Infomap returns about 2,345 (0.7486), "
         "Walktrap 4,567 (0.7222); SN-LPA returns 1,209 (0.5745). Likely the number of communities; untested.", ACC, ORT),
        ("Higher Q can mean a worse match", "On Coauthor-Physics a more modular partition (Q 0.520 vs 0.345) agrees "
         "less with the coarse labels. No graph-only rule can know how coarse the labels are.", ACC, ORT),
        ("Post-hoc choices", "ρ = 1.5 was picked on development data and the moves gate after the Karate failure. "
         "β = 0.8 comes from the paper.", BLUE, BLT),
        ("Not directly comparable to the paper", "Different SNAP subgraphs and NMI normalisation; six of its "
         "baselines have no public code. Leiden is not included.", BLUE, BLT),
        ("Speed", "Pure Python, about 24% slower than our baseline; Stage 1 grows faster than linearly.", MUTED, GRY),
        ("Boundary errors that no local rule can fix", "At μ = 0.6 about half the misplaced nodes have more links into "
         "another true community than into their own.", MUTED, GRY)]
for i, (t, d, c, f) in enumerate(lims):
    x = 0.6 + (i % 2) * 6.15
    y = 1.55 + (i // 2) * 1.42
    box(s, x, y, 5.95, 1.3, fill=f)
    text(s, x + 0.25, y + 0.13, 5.5, 0.3, t, size=13.5, bold=True, color=INK)
    text(s, x + 0.25, y + 0.47, 5.5, 0.8, d, size=12, line=1.05)
box(s, 0.6, 5.85, 12.1, 1.0, fill=ORT)
text(s, 0.85, 5.97, 11.6, 0.3, "Stage 3: wrong overlap rate on SNAP-Amazon and SNAP-DBLP", size=13.5, bold=True, color=INK)
text(s, 0.85, 6.31, 11.6, 0.5, [[("SNAP-Amazon: ", {"b": True}), "81% of nodes truly overlap, WAS flags 4.0%.   ",
     ("SNAP-DBLP: ", {"b": True}), "15% overlap, WAS flags 24.7%.   A fixed β cannot fit both: this is future work."]],
     size=12, line=1.08)
footer(s, k)
notes(s, "The limits, plainly. SNAP-Youtube is where we lose most. Coauthor-Physics shows a deeper problem: "
         "modularity and the labels can disagree, and nothing that only looks at the graph can tell. Stage 3 also "
         "gets the overlap rate wrong: it flags far too few overlapping nodes on Amazon and too many on DBLP, and one "
         "fixed beta cannot fit both. Some of our choices were made after seeing data, and we say so.")

# ================================================================ 29. mid-sem vs delivered
s, k = nxt()
header(s, "06 · Deliverables", "Mid-Sem Plan vs Delivered")
rows = [["Planned at mid-sem", "Status", "What we delivered"],
        ["Gate the merge to stop SNAP-DBLP over-merging", ("Done", {"c": GREEN, "b": True}),
         "Map-equation stop: DBLP kept at 0.7667, worst case −0.008"],
        ["Close Karate's last-node gap", ("Explained", {"c": BLUE, "b": True}),
         "Node 8 cannot be placed by structure; the paper's own LPA agrees"],
        ["Calibrate Stage 3's overlap rate", ("Tried", {"c": BLUE, "b": True}),
         "Near-tie rule helps DBLP, loses on LFR; kept optional"],
        ["Revisit the LLM stage", ("Closed", {"c": MUTED, "b": True}),
         "Needs ~90% accuracy; local models reach 81.7%"]]
table(s, 0.6, 1.6, [4.4, 1.3, 6.4], rows, size=14, rowh=0.95, aligns=[L, L, L], head_size=13, name="Mid-sem table")
footer(s, k)
notes(s, "These are the items we planned at mid-sem. The merge problem is solved. Karate turned out to be one structurally impossible node. "
         "The overlap rate was tried but is still open, and the LLM stage is closed.")

# ================================================================ 31. future work
s, k = nxt()
header(s, "06 · Outlook", "Future Work")
fut = [("SNAP-Youtube", "Test whether the gap comes from the number of communities, starting with a size-aware stop "
        "for the merge and the moves.", ACC, ORT),
       ("A guard safe on coarse truth", "Coauthor-Physics shows a higher Q can mean a worse match. Any new guard must "
        "pass fresh graphs.", ACC, ORT),
       ("Faster Stage 1", "Update the CTS of a growing community incrementally to get back near-linear growth.",
        BLUE, BLT)]
for i, (t, d, c, f) in enumerate(fut):
    x = 0.6 + i * 4.1
    y = 1.6
    box(s, x, y, 3.85, 2.35, fill=f)
    node(s, x + 0.45, y + 0.5, 0.22, c, str(i + 1), size=11)
    text(s, x + 0.25, y + 0.92, 3.4, 0.35, t, size=15, bold=True, color=INK)
    text(s, x + 0.25, y + 1.32, 3.4, 0.95, d, size=12, line=1.08)
# ---- Stage 3 overlap rate (full width)
y = 4.15
box(s, 0.6, y, 12.1, 2.7, fill=GRT)
node(s, 1.05, y + 0.5, 0.22, GREEN, "4", size=11)
text(s, 0.85, y + 0.92, 11.6, 0.35, "Stage 3: calibrate the overlap rate", size=15, bold=True, color=INK)
text(s, 0.85, y + 1.35, 11.6, 1.2, [
     {"r": [("SNAP-Amazon: ", {"b": True}), "81% of nodes truly overlap, WAS flags 4.0%.   ",
            ("SNAP-DBLP: ", {"b": True}), "15% overlap, WAS flags 24.7%."], "after": 6},
     {"r": "A fixed β cannot fit both. Goal: a label-free way to set, per graph, how many nodes Stage 3 flags."}],
     size=13, line=1.1)
footer(s, k)
notes(s, "Next steps follow directly from the limits: the Youtube gap, a guard that is safe on coarse labels, and a "
         "faster Stage 1. The biggest open problem is Stage 3: on SNAP-Amazon 81 percent of nodes truly overlap but "
         "we flag 4 percent, on SNAP-DBLP 15 percent overlap and we flag almost 25 percent, so one fixed beta cannot "
         "work and the overlap rate has to be set per graph without labels.")

# ================================================================ 32. takeaways (dark)
s, k = nxt(INK)
header(s, "06 · Outlook", "Three Takeaways", dark=True)
tk = [("1", "One missing term", "TPOC-LPA's Stage 2 is the γ = 0 end of the LPAm family. That single size term "
       "explains both the collapse on dense graphs and the fragments on sparse ones."),
      ("2", "Let the graph choose the scale", "Running both ends and comparing their scales removes the collapse "
       "(email-Eu 0.00 → 0.67) and gives the best mean rank on 11 real networks."),
      ("3", "Test where you did not design", "Held-out graphs overturned two of our early 'safe' wins. All six changes "
       "stay opt-in, and the losses are reported.")]
for i, (nn, t, d) in enumerate(tk):
    x = 0.6 + i * 4.1
    box(s, x, 1.7, 3.85, 3.9, fill="243044")
    text(s, x + 0.3, 1.9, 1, 0.7, nn, size=36, bold=True, font=HEAD, color="F4A27F")
    text(s, x + 0.3, 2.75, 3.3, 0.7, t, size=17, bold=True, color=WHITE, line=1.05)
    text(s, x + 0.3, 3.55, 3.3, 2.0, d, size=13, color="D5DAE1", line=1.12)
text(s, 0.6, 5.95, 12.1, 0.6, "The fix was not a cleverer score. It was knowing when the size term should be on.",
     size=18, italic=True, font=HEAD, color="F4A27F")
footer(s, k, dark=True)
notes(s, "Three things to remember. One missing term explains the failures. Letting the graph choose between the two "
         "ends of the family fixes the collapse. And testing on graphs we did not design on kept us honest.")

# ================================================================ 33. thank you
s, k = nxt(INK)
text(s, 0.75, 0.75, 7, 0.3, "SN-LPA  ·  END-SEMESTER REVIEW  ·  GROUP 141", size=10.5, bold=True, color="F4A27F", spc=120)
text(s, 0.75, 1.3, 6.6, 1.0, "Thank You", size=56, bold=True, font=HEAD, color=WHITE)
text(s, 0.75, 2.5, 6.3, 0.5, "Questions and discussion", size=20, color="D5DAE1", font=HEAD)
draw_graph(s, 7.55, 0.85, 5.1, 3.6, r=0.2, edge="56627A", ew=1.25)
for i, (lab, val) in enumerate([("TEAM", "Lakshay  (2023UCA1838)\nAman Tomar  (2023UCA1818)"),
                                ("SUPERVISOR", "Dr. Vandana Bhatia"),
                                ("DEPARTMENT", "Computer Science and Engineering, NSUT")]):
    x = [0.75, 4.35, 7.25][i]
    w = [3.4, 2.7, 4.5][i]
    text(s, x, 5.85, w, 0.25, lab, size=9.5, bold=True, color="F4A27F", spc=100)
    text(s, x, 6.15, w, 0.8, val.split("\n"), size=13, color=WHITE, line=1.15)
notes(s, "Thank you. We are happy to take questions, and we can show the worked example or any table in more detail.")

prs.core_properties.title = "SN-LPA: End-Semester Review"
prs.core_properties.author = "Lakshay, Aman Tomar"
prs.save(OUT)
import lib
with open(os.path.join(os.path.dirname(OUT), "Grp141_PPT_speaker_notes.txt"), "w") as fh:
    for i, t in enumerate(lib.NOTES, start=1):
        fh.write(f"Slide {i}\n{t}\n\n")
print("saved", OUT, "slides:", len(prs.slides))
