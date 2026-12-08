import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
base, out = sys.argv[1], sys.argv[2]
runs = [("A) Not routed (local)", f"{base}/mmlu_self"), ("B) Routed", f"{base}/mmlu_routed")]
subjects = ["professional_law", "moral_scenarios", "miscellaneous", "professional_psychology"]
colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
WIN, STRIDE = 300, 30   # window of past global requests, moving by STRIDE
plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.5})
fig = plt.figure(figsize=(7.0, 3.4))
outer = fig.add_gridspec(1, 2, wspace=0.08)
for c, (title, rdir) in enumerate(runs):
    df = pd.read_csv(f"{rdir}/results.csv", sep="|").sort_values("request_id")
    df = df[df.error.isna()]
    inner = outer[c].subgridspec(2, 2, hspace=0.45, wspace=0.12)
    for k, subj in enumerate(subjects):
        ax = fig.add_subplot(inner[k // 2, k % 2])
        d = df[df.subject == subj]
        ts = np.arange(WIN, df.request_id.max() + 1, STRIDE)
        for n in range(4):
            ys = []
            for t in ts:
                w = d[(d.request_id > t - WIN) & (d.request_id <= t)]
                ys.append(100 * (w.processed_by == n).mean() if len(w) else np.nan)
            ax.plot(ts, ys, color=colors[n], lw=0.8, label=f"Node {n}")
        ax.set_ylim(-3, 103); ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(color="#e5e5e2", lw=0.4); ax.set_axisbelow(True)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        ax.set_title(subj.replace("_", " ").title(), fontsize=7)
        ax.tick_params(labelsize=6)
        if k % 2: ax.set_yticklabels([])
        elif c == 0: ax.set_ylabel("% of requests", fontsize=6.5)
        if k // 2: ax.set_xlabel("global request index (time)", fontsize=6.5)
        else: ax.set_xticklabels([])
    fig.text(0.29 + 0.43 * c, -0.02, title, ha="center", fontsize=8.5)
h, l = ax.get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.03))
fig.savefig(out, bbox_inches="tight")
fig.savefig(out.replace(".pdf", ".png"), dpi=200, bbox_inches="tight")
