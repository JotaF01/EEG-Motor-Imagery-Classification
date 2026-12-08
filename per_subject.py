from pathlib import Path

import mne
import numpy as np
import pandas as pd
from mne.datasets import eegbci
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

mne.set_log_level("WARNING")

BASE_DIR = Path("eegmmidb")
RESULT_DIR = Path("results")
SUBJECTS = range(1, 21)
RUNS = [4, 8, 12]
SEED = 42

def load_subject(subject):
    files = [BASE_DIR / f"S{subject:03d}" / f"S{subject:03d}R{run:02d}.edf" for run in RUNS]
    raw = mne.concatenate_raws([mne.io.read_raw_edf(f, preload=True) for f in files])
    eegbci.standardize(raw)
    raw.filter(8.0, 30.0, fir_design="firwin", skip_by_annotation="edge")
    events, _ = mne.events_from_annotations(raw, event_id=dict(T1=0, T2=1))
    picks = mne.pick_types(raw.info, eeg=True, exclude="bads")
    epochs = mne.Epochs(raw, events, tmin=1.0, tmax=4.0, picks=picks, baseline=None, preload=True)

    X = epochs.get_data(copy=False)
    y = epochs.events[:, -1]
    return X, y

def evaluate(X, y):
    model = Pipeline([
        ("csp", CSP(n_components=4, reg=None, log=True)),
        ("lda", LinearDiscriminantAnalysis()),
    ])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    return cross_val_score(model, X, y, cv=cv)

rows = []
for subject in SUBJECTS:
    X, y = load_subject(subject)
    scores = evaluate(X, y)
    rows.append({"subject": subject, "n_trials": len(y),
                 "acc_mean": scores.mean(), "acc_std": scores.std()})
    print(f"S{subject:03d}: {scores.mean():.3f} +/- {scores.std():.3f} ({len(y)} ensayos)")

df = pd.DataFrame(rows)
RESULT_DIR.mkdir(exist_ok=True)
df.to_csv(RESULT_DIR / "per_subject_csp_lda.csv", index=False)

print("\n=====================")
print(f"20 subjects mean: {df.acc_mean.mean():.3f} +/- {df.acc_mean.std():.3f}")
print(f"Best subject: S{int(df.loc[df.acc_mean.idxmax(), 'subject']):03d} ({df.acc_mean.max():.3f})")
print(f"Worst subject: S{int(df.loc[df.acc_mean.idxmin(), 'subject']):03d} ({df.acc_mean.min():.3f})")
print("Save results/per_subject_csp_lda.csv")
