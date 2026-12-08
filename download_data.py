import shutil
from pathlib import Path
from mne.datasets import eegbci

SUBJECTS = range(1, 21)
RUNS = [4, 8, 12]
DEST = Path("eegmmidb")

for subject in SUBJECTS:
    files = eegbci.load_data(subject, runs=RUNS, update_path=True)
    folder = DEST / f"S{subject:03d}"
    folder.mkdir(parents=True, exist_ok=True)
    for f in files:
        shutil.copy(f, folder / Path(f).name)
    print(f"S{subject:03d} listo")
print("Complete Download")