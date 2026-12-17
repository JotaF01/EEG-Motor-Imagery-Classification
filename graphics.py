import json
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib import rc_context
from matplotlib.figure import Figure

class ReportCharts:
    TEXT,MUTED,GRID,SEED = "#191919","#666666","#e6e6e6","#b3b3b3"
    METHODS = (("csp_lda","CSP+LDA","#00b894"),("paper_net","Paper network","#f47230"),("evolved_net","Evolved network","#257de0"),)
    RC = {
        "font.size":10,"axes.edgecolor": MUTED,"axes.labelcolor": TEXT,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right":False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth":0.8,
        "axes.axisbelow": True, "legend.frameon": False,
    }
    def __init__(self,results_dir="results"):
        self.results = Path(results_dir)
        self.out = self.results/"figures"
        self.out.mkdir(parents=True,exist_ok=True)
        self.history = json.loads((self.results/"evolution_history.json").read_text())
        self.table = pd.read_csv(self.results/"finalcomparison.csv")
        self.blue = self.METHODS[2][2]
        self.orange = self.METHODS[1][2]

    def _canvas(self, width, height):
        fig = Figure(figsize=(width, height))
        return fig, fig.add_subplot()

    def _save(self,fig,name):
        fig.tight_layout()
        path = self.out / name
        fig.savefig(path,dpi=200)
        return path
    def _title(self, ax, text, **kw):
        ax.set_title(text, loc="left", color=self.TEXT, **kw)
    def _chance(self, ax, label_at=None):
        ax.axhline(0.5,color=self.MUTED,linewidth=1,linestyle=":")
        if label_at is not None:
            ax.text(label_at,0.5,"chance", color=self.MUTED,va="bottom",ha="right",fontsize=9)

    def convergence(self):
        fig, ax=self._canvas(7,4)
        y = np.array([h["fitness"]for h in self.history])
        first_gen = np.array([h["op"]=="initial"for h in self.history])
        x = np.arange(1, len(y)+1)
        best = np.maximum.accumulate(y)
        marker = dict(s=28,edgecolor="white", linewidth=1, zorder=3)
        ax.scatter(x[first_gen],y[first_gen], color=self.SEED, label="Initial population", **marker)
        ax.scatter(x[~first_gen],y[~first_gen],color=self.blue, alpha=0.55,label="Mutated child", **marker)
        ax.step(x,best,where="post",color=self.blue,linewidth=2,label="Best so far",zorder=4)
        ax.axhline(y[0],color=self.orange, linewidth=1.5,linestyle="--",zorder=2)
        ax.text(len(y),y[0], "paper design",color=self.TEXT, va="bottom",ha="right",fontsize=9, bbox=dict(facecolor="white",edgecolor="none",pad=1))
        ax.text(len(y),best[-1],f"{best[-1]:.3f}",color=self.TEXT,va="center",ha="left",fontsize=9)
        ax.set_xlim(0,len(y)+5)
        ax.set_xlabel("Network evaluated")
        ax.set_ylabel("Fitness(mean CV accuracy, search subject)")
        self._title(ax, "Regularized evolution: search progress")
        ax.legend(loc="upper left")
        return self._save(fig,"converge.png")

    def per_subject(self):
        fig, ax = self._canvas(10,4.2)
        data = self.table.sort_values("csp_lda",ascending=False)
        slots = np.arange(len(data))
        bar_w = 0.27
        for k,(col,label,color) in enumerate(self.METHODS):
            ax.bar(slots+(k-1) * bar_w, data[col].values, width=bar_w-0.03, color=color,label=label, edgecolor="white",linewidth=1)

        self._chance(ax,label_at=len(data)-0.5)
        ax.set_xticks(slots,[f"S{s:03d}"for s in data["subject"]],rotation=45, ha="right")
        ax.set_ylim(0,1)
        ax.set_ylabel("Accuracy (5 fold CV)")
        self._title(ax,"Held out subjects (never seen by the search)")
        ax.legend(ncol=3, loc="upper right", bbox_to_anchor=(1,1.12))
        ax.grid(axis="x",visible=False)
        return self._save(fig,"persubject.png")

    def summary(self):
        fig, ax=self._canvas(6,4.2)
        noise = np.random.default_rng(0)
        for k, (col,lable,color) in enumerate(self.METHODS):
            values = self.table[col].values
            spread = k + noise.uniform(-0.12,0.12,len(values))
            ax.scatter(spread,values,s=36,color=color, alpha=0.75,edgecolor="white",linewidth=1,zorder=3)
            avg = values.mean()
            ax.hlines(avg,k-0.25,k+0.25,color=self.TEXT, linewidth=2,zorder=4)
            ax.text(k+0.28,avg,f"{avg:.3f}",va="center",color=self.TEXT, fontsize=10)
        self._chance(ax)
        ax.set_xticks(range(len(self.METHODS)),[m[1]for m in self.METHODS])
        ax.set_xlim(-0.5,len(self.METHODS)-0.3)
        ax.set_ylim(0.3,0.95)
        ax.set_ylabel("Accuracy per subject (5 fold CV)")
        self._title(ax,"17 held out subjects: each dot is one person, bar = mean", fontsize=10)
        ax.grid(axis="x",visible=False)
        return self._save(fig, "summary.png")
    def build_all(self):
        with rc_context(self.RC):
            return [self.convergence(), self.per_subject(),self.summary()]

if __name__=="__main__":
    for path in ReportCharts().build_all():
        print(f"Saved: {path}")