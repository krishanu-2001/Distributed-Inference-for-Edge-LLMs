import sys, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
base = "runs/tacc/job_3576244"
out = sys.argv[1]
runs = [("Routed", f"{base}/mmlu_routed"), ("Local", f"{base}/mmlu_self")]
subjects = [("professional_law", "Professional law"), ("moral_scenarios", "Moral scenarios")]
colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
W = 50
plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.5,
                     "xtick.major.width": 0.5, "ytick.major.width": 0.5})
fig, axes = plt.subplots(2, 2, figsize=(3.3, 2.5), sharex="row", sharey=True)
for c, (rname, rdir) in enumerate(runs):
    df = pd.read_csv(f"{rdir}/results.csv", sep="|").sort_values("request_id")
    df = df[df.error.isna()]
    for r, (subj, label) in enumerate(subjects):
        d = df[df.subject == subj].reset_index(drop=True)
        ax = axes[r, c]
        for n in range(4):
            share = (d.processed_by == n).astype(float).rolling(W, min_periods=W).mean() * 100
            ax.plot(d.index, share, color=colors[n], lw=1.0, label=f"Node {n}")
        ax.set_ylim(-3, 103); ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis="y", color="#e5e5e2", lw=0.4); ax.set_axisbelow(True)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        if r == 0: ax.set_title(rname, fontsize=7.5)
        if c == 0: ax.set_ylabel(f"{label}\nshare (%)")
        if r == 1: ax.set_xlabel("subject request index")
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=6.5,
           handlelength=1.4, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=0.6, w_pad=0.4)
fig.savefig(out, bbox_inches="tight")
fig.savefig(out.replace(".pdf", ".png"), dpi=200, bbox_inches="tight")
