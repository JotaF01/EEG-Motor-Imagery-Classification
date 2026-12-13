from pathlib import Path
import pandas as pd
from datacharger import DEVICE,PAPER_GENOME, cross_validate, load_subject

REPRESENTATIVE = {7:"best",20:"medium",8:"worst"}
OUT = Path("result")/"nn_paper_genome.csv"

def evaluate_subject(subject):
    X, y = load_subject(subject)
    scores = cross_validate(PAPER_GENOME, X,y)
    return {"subject":subject, "acc_mean":scores.mean(),"acc_std":scores.std()}

if __name__=="__main__":
    print(f"Device: {DEVICE}\n")
    results = []

    for subject, role in REPRESENTATIVE.items():
        row = evaluate_subject(subject)
        results.append(row)
        print(f"S{subject:03d}({role:>10}): {row['acc_mean']:.3f}+/-{row['acc_std']:.3f}")

    table = pd.DataFrame(results)
    OUT.parent.mkdir(exist_ok=True)
    table.to_csv(OUT,index=False)
    print("-"*40)
    print(f"Average:{table['acc_mean'].mean():.3f}")
    print(f"Save in {OUT}")