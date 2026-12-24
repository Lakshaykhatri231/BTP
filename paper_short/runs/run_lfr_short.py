"""M1-M4 configuration (motif + guard + size-normalised gain + granularity rule) on the paper's LFR settings N1-N6,
same graphs as phase6_baselines/run_lfr.py (same generator call, seeds 1..5). Also re-scores the reproduction
(defaults = TPOC-LPA) as a check against results/lfr_<N>.json.  -> runs/lfr_short.json"""
import sys, os, json, time
P6 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "kaggle-tpoc-lpa", "phase6_baselines")
sys.path.insert(0, P6); sys.path.insert(0, os.path.join(P6, ".."))
from baselines import nmi_of, modularity_of
from lfr_sweep import generate_lfr
from tpoc_lpa import tpoc_lpa
NETS = {"N1": (1000, 50, 15, 50, 0.1), "N2": (1000, 50, 15, 50, 0.6), "N3": (5000, 50, 20, 100, 0.1),
        "N4": (5000, 50, 20, 100, 0.6), "N5": (10000, 100, 20, 200, 0.1), "N6": (10000, 100, 20, 200, 0.6)}
OUTF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lfr_short.json")
res = json.load(open(OUTF)) if os.path.exists(OUTF) else {}
for net, (n, kmax, cmin, cmax, mu) in NETS.items():
    for seed in range(1, 6):
        key = f"{net}|{seed}"
        if key in res: continue
        G, truth = generate_lfr(n=n, mu=mu, average_degree=20, max_degree=kmax, min_community=cmin, max_community=cmax, seed=seed)
        row = {}
        for tag, kw in (("repro", {}), ("short", dict(sim="tri_overlap", guard=True, refine="granularity"))):
            t0 = time.time(); L = tpoc_lpa(G, **kw)[0]
            row[tag] = dict(NMI=nmi_of(G, truth, L), Q=modularity_of(G, L), k=len(set(L.values())), sec=time.time() - t0)
        res[key] = row; json.dump(res, open(OUTF, "w"), indent=1)
        print(net, seed, {t: round(v["NMI"], 4) for t, v in row.items()}, flush=True)
