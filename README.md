# Evolving a Neural network for EEG Motor Imagery Classification

Final Project for **CSC 457 Evolutionary AI**

Jesus Ramirez

The project focuses on classifying EEG signals related to imagined left and right hand movements. First, a CSP + LDA baseline was implemented. Then, the CNN-LSTM model from Hwaidi and Ghanem (2026) was produced and improved using regularizaed evolutuion to find a more effefctive architecture. The resuslts and findins are discussed in the report.

Fork of [arshc0der/EEG-Motor-Imagery-Classification](https://github.com/arshc0der/EEG-Motor-Imagery-Classification) (`main.ipynb` is the original baseline).

## Installation

Requires Python 3.10+

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install mne sckit-learn matplotlib
numpy pandas scipy jupyter
python -m pip install torch --index-url
https://download.pytorch.org/whl/cu126
python download_data.py
```

Only for GPU gtx 1050 ti other models, see [pytorch.org](https://pytorch.org/get-started/locally/).

Downloads the [PhysioNet EEGMMIDB]
(https://physionet.org/content/eegmmidb/1.0.0/) dataset (subjects S001-S020, runs 4,8,12) into `eegmmidb/`

## Hot to run it 

First, `main.ipynb` generates the baselin results. Next, `per_subject.py` evaluates the CSP+LDA model for each subject, and `baseline.py` reproduces the neural network described in the paper. Regularized evolution is then applied through `evolve.py` to find better architectures. Model comparisons are performed with `testing.py` and `graphics.py` creates the figures used in the report. Shared code for data loading, training, and network definition is contained in `datacharger.py`.

## References

- Hwaidi, J. & Ghanem, M. C. (2026). *Motor imagery EEG signal classification using minimally random convolutional kernel transform and hybrid deep learning.* NeuroImage, 328, 121816.
- Real, E. et al. (2019). *Regularized evolution for image classifier architecture search.* AAAI.
- Original baseline: [arshc0der/EEG-Motor-Imagery-Classification](https://github.com/arshc0der/EEG-Motor-Imagery-Classification)

