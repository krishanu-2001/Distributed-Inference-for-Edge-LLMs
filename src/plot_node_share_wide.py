import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
base, out = sys.argv[1], sys.argv[2]
runs = [("Local", f"{base}/mmlu_self"), ("Routed", f"{base}/mmlu_routed")]
subjects = ["professional_law", "moral_scenarios", "miscellaneous", "professional_psychology"]
colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
WIN, STRIDE = 300, 30
plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.5})
fig, axes = plt.subplots(2, 4, figsize=(7.0, 1.95), sharex=True, sharey=True)
for r, (rname, rdir) in enumerate(runs):
    df = pd.read_csv(f"{rdir}/results.csv", sep="|").sort_values("request_id")
    df = df[df.error.isna()]
    ts = np.arange(WIN, df.request_id.max() + 1, STRIDE)
    for k, subj in enumerate(subjects):
        ax = axes[r, k]; d = df[df.subject == subj]
        for n in range(4):
            ys = [100 * (w.processed_by == n).mean() if len(w) else np.nan
                  for w in (d[(d.request_id > t - WIN) & (d.request_id <= t)] for t in ts)]
            ax.plot(ts, ys, color=colors[n], lw=0.8, label=f"Node {n}")
        ax.set_ylim(-3, 103); ax.set_yticks([0, 50, 100]); ax.set_xticks([0, 5000, 10000])
        ax.grid(color="#e5e5e2", lw=0.4); ax.set_axisbelow(True)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        ax.tick_params(labelsize=6, length=2)
        if r == 0: ax.set_title(subj.replace("_", " ").capitalize(), fontsize=7)
        if k == 0: ax.set_ylabel(f"{rname}\n% of requests", fontsize=6.5)
        if r == 1: ax.set_xlabel("global request index", fontsize=6.5)
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, 1.06))
fig.tight_layout(h_pad=0.4, w_pad=0.3)
fig.savefig(out, bbox_inches="tight")
fig.savefig(out.replace(".pdf", ".png"), dpi=200, bbox_inches="tight")
