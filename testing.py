import json
import time
from pathlib import Path
import pandas as pd
from scipy.stats import wilcoxon
from datacharger import PAPER_GENOME,cross_validate,load_subject

SEARCH_SUBJECTS = {7,20,8}
HELD_OUT = [s for s in range(1,21) if s not in SEARCH_SUBJECTS]
RESULTS =Path("results")
best_genome = json.loads((RESULTS/"best_genome.json").read_text())
csp_file = next(RESULTS.glob("per_subject_csp_l*.csv"))
csp = pd.read_csv(csp_file).set_index("subject")["acc_mean"]

print(f"Evolved net: {best_genome}")
print(f"testing in {len(HELD_OUT)} new subjects...\n")

t0 = time.time()
rows = []
for s in HELD_OUT:
    X,y = load_subject(s)
    paper = cross_validate(PAPER_GENOME,X,y).mean()
    evolved = cross_validate(best_genome,X,y).mean()
    rows.append({"subject":s, "csp_lda": csp[s],"paper_net":paper,"evolved_net": evolved})
    print(f"S{s:03d} CSP+LDA {csp[s]:.3f} | paper {paper:.3f} | evolved{evolved:.3f}")
table = pd.DataFrame(rows)
table.to_csv(RESULTS/"finalcomparison.csv", index=False)

means = table[["csp_lda","paper_net","evolved_net"]].mean()
print("\n======== MEAN (new 17 subjects)====")
print(f"CSP+LDA: {means['csp_lda']:.3f}")
print(f"Paper net: {means['paper_net']:.3f}")
print(f"Evolved net: {means['evolved_net']:.3f}")

print("\n========Wilcoxon testing====")
p1 = wilcoxon(table["evolved_net"],table["paper_net"]).pvalue
p2 = wilcoxon(table["evolved_net"],table["csp_lda"]).pvalue
print(f"Evolved vs paper: p = {p1:.4f}")
print(f"Evolved vs CSP+LDA: p = {p2:.4f}")
wins = (table["evolved_net"]>table["paper_net"]).sum()
print(f"\n the evolved wins to the paper one in {wins} of {len(table)}subjects")
print(f"Time total: {(time.time()-t0)/60:.1f}min")