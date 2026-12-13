from pathlib import Path
import mne 
import numpy as np
import torch
from mne.datasets import eegbci
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

mne.set_log_level("WARNING")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_ROOT = Path("eegmmidb")
MI_RUNS = (4,8,12)
BAND = (8.0, 30.0)
WINDOW = (1.0, 4.0)
CROP, STRIDE = 160,80
BATCH = 64

PAPER_GENOME = dict(
    conv=[dict(f=16,k=3), dict(f=32,k=3)],
    lstm=100,
    dense=[100,50],
    dropout=0.5,
)

def load_subject(subject):
    folder = DATA_ROOT/f"S{subject:03d}"
    raws = [mne.io.read_raw_edf(folder / f"S{subject:03d}R{r:02d}.edf",preload=True)
            for r in MI_RUNS]
    raw = mne.concatenate_raws(raws)
    eegbci.standardize(raw)
    raw.filter(*BAND, fir_design="firwin",skip_by_annotation="edge")

    events, _= mne.events_from_annotations(raw, event_id={"T1":0,"T2":1})
    eeg = mne.pick_types(raw.info, eeg=True, exclude="bads")
    epochs = mne.Epochs(raw,events,tmin=WINDOW[0], tmax=WINDOW[1],
                        picks=eeg, baseline=None, preload=True)
    return epochs.get_data(copy=False).astype(np.float32), epochs.events[:,-1]

def zscore_by_channel(train,test):
    mu = train.mean(axis=(0,2), keepdims=True)
    sigma = train.std(axis=(0,2), keepdims=True)+ 1e-8
    return(train-mu)/sigma, (test-mu)/sigma

def slice_windows(X):
    views = sliding_window_view(X, CROP,axis=2)[:,:,::STRIDE]
    return np.ascontiguousarray(views.transpose(0,2,1,3))

class GenomeNet(nn.Module):
    def __init__(self, genome, in_channels):
        super().__init__()
        p = genome["dropout"]

        conv,width = [], in_channels
        for spec in genome["conv"]:
            conv.extend([nn.Conv1d(width,spec["f"],spec["k"]),
                         nn.BatchNorm1d(spec["f"]),
                         nn.ReLU()])
            width = spec["f"]
        conv.extend([nn.Dropout(p),nn.MaxPool1d(2)])
        self.encoder = nn.Sequential(*conv)
        self.recurrent = nn.LSTM(width,genome["lstm"],batch_first=True) if genome["lstm"] else None
        width = genome["lstm"] or width
        dense = []

        for units in genome["dense"]:
            dense.extend([nn.Linear(width,units), nn.ReLU(),nn.Dropout(p/2)])
            width = units
        dense.append(nn.Linear(width,2))
        self.classifier = nn.Sequential(*dense)

    def forward(self,x):
        z = self.encoder(x)
        if self.recurrent is None:
            summary = z.mean(dim=-1)
        else:
            _, (hidden,_) = self.recurrent(z.permute(0,2,1))
            summary = hidden[-1]
        return self.classifier(summary)

def train_and_score(genome, X_tr, y_tr, X_te, y_te, epochs=30, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    X_tr,X_te = zscore_by_channel(X_tr,X_te)
    win_tr,win_te = slice_windows(X_tr),slice_windows(X_te)
    n_win = win_tr.shape[1]

    inputs = torch.from_numpy(win_tr.reshape(-1, *win_tr.shape[2:])).to(DEVICE)
    targets = torch.from_numpy(np.repeat(y_tr,n_win)).long().to(DEVICE)
    loader = DataLoader(TensorDataset(inputs,targets), batch_size=BATCH, shuffle=True)
    net = GenomeNet(genome,X_tr.shape[1]).to(DEVICE)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-3)
    criterion = nn.CrossEntropyLoss()

    net.train()
    for _ in range(epochs):
        for xb, yb in loader:
            optimizer.zero_grad()
            criterion(net(xb),yb).backward()
            optimizer.step()
    net.eval()
    with torch.inference_mode():
        test_in = torch.from_numpy(win_te.reshape(-1,*win_te.shape[2:])).to(DEVICE)
        prob = net(test_in).softmax(dim=1).cpu().numpy()
    vote = prob.reshape(len(y_te),n_win,2).mean(axis=1).argmax(axis=1)
    return float(np.mean(vote == y_te))

def cross_validate(genome, X,y, epochs=30, seed=0):
    splitter = StratifiedKFold(n_splits=5,shuffle=True, random_state=42)
    fold_scores = []
    for train_idx, test_idx in splitter.split(X,y):
        acc = train_and_score(genome, X[train_idx], y[train_idx],
                              X[test_idx], y[test_idx],epochs,seed)
        fold_scores.append(acc)
    return np.asarray(fold_scores)
