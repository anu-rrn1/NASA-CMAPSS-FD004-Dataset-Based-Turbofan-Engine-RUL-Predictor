# -*- coding: utf-8 -*-
# Cell 0
import sys, os
print("Python", sys.version)
try:
    import torch
    print("PyTorch", torch.__version__, "CUDA available:", torch.cuda.is_available())
except Exception as e:
    print("PyTorch import error:", e)
    raise

# Cell 1
from google.colab import drive
drive.mount('/content/drive')

DATA_DIR = "/content/drive/MyDrive/CMAPSSData"
assert os.path.exists(DATA_DIR), f"DATA_DIR not found: {DATA_DIR}"
print("DATA_DIR:", DATA_DIR)
print("Files:", sorted(os.listdir(DATA_DIR)))

# Cell 2 (run once if required)
!pip install -q tqdm matplotlib scikit-learn pandas

# Cell 3
import pandas as pd
import numpy as np
import os, glob

def load_cmapss_file(path):
    cols = ["id","cycle"] + [f"op{i}" for i in range(1,4)] + [f"s{i}" for i in range(1,22)]
    df = pd.read_csv(path, sep="\s+", header=None, names=cols)
    return df

files = sorted([os.path.join(DATA_DIR, f) for f in os.listdir(DATA_DIR)])
def find_file(key):
    for f in files:
        if key in os.path.basename(f):
            return f
    return None

train_f = find_file("train_FD004") or find_file("FD004_train") or find_file("train_FD004.txt")
test_f  = find_file("test_FD004")  or find_file("FD004_test")  or find_file("test_FD004.txt")
rul_f   = find_file("RUL_FD004")   or find_file("FD004_RUL")   or find_file("RUL_FD004.txt")

if not (train_f and test_f and rul_f):
    print("Found files:", files)
    raise RuntimeError("Could not find train/test/RUL FD004 files. Check DATA_DIR contents.")

train_df = load_cmapss_file(train_f)
test_df  = load_cmapss_file(test_f)
rul_vals = np.loadtxt(rul_f).astype(int)

print("Loaded:", train_f, train_df.shape)
print("Loaded:", test_f, test_df.shape)
print("RUL length:", len(rul_vals))

# Cell 3.1 — Engine-wise normalization
from sklearn.preprocessing import StandardScaler

def normalize_per_engine(df, feature_cols):
    parts = []
    for eid, g in df.groupby('id'):
        feats = g[feature_cols].values.astype('float32')
        if len(feats) == 0:
            continue
        s = StandardScaler().fit(feats)
        feats_n = (feats - s.mean_) / (s.scale_ + 1e-8)
        g2 = g.copy()
        g2.loc[:, feature_cols] = feats_n
        parts.append(g2)
    out = pd.concat(parts, axis=0).sort_index()
    return out

FEATURE_COLS = [c for c in train_df.columns if c not in ['id','cycle']]
train_df_norm = normalize_per_engine(train_df, FEATURE_COLS)
test_df_norm  = normalize_per_engine(test_df, FEATURE_COLS)

print("Normalized per-engine. Example shapes:", train_df_norm.shape, test_df_norm.shape)

# Cell 4
from sklearn.preprocessing import StandardScaler
from collections import defaultdict
import numpy as np

WINDOW = 30
STEP = 1
CLIP_RUL = 125

FEATURE_COLS = [c for c in train_df.columns if c not in ['id','cycle']]

def build_windows_from_df(df, window=WINDOW, step=STEP, clip=CLIP_RUL):
    X_windows = []
    Y_rul = []
    engine_ids = []
    engine_map = []
    for engine_id, g in df.groupby('id'):
        g = g.reset_index(drop=True)
        cycles = g['cycle'].values
        max_cycle = cycles.max()
        rul_each = np.clip(max_cycle - cycles, 0, clip)
        feats = g[FEATURE_COLS].values  # (T, F)
        if feats.shape[0] < window:
            continue
        for start in range(0, feats.shape[0] - window + 1, step):
            win = feats[start:start+window]
            target = rul_each[start + window - 1]
            X_windows.append(win)
            Y_rul.append(target)
            engine_map.append(engine_id)
    if len(X_windows)==0:
        return np.zeros((0,window,len(FEATURE_COLS))), np.zeros((0,)), []
    X = np.stack(X_windows)
    Y = np.array(Y_rul, dtype=np.float32)
    return X, Y, engine_map

print("Building train windows...")
X_train_all, Y_train_all, train_engine_map = build_windows_from_df(train_df, WINDOW, STEP, CLIP_RUL)
print("Train windows:", X_train_all.shape)

print("Building test windows...")
def build_test_windows(test_df, rul_values, window=WINDOW, clip=CLIP_RUL):
    X_test = []; Y_test = []; engine_map=[]
    engine_ids = sorted(test_df['id'].unique())
    rul_map = {eid: rul_values[i] for i,eid in enumerate(engine_ids[:len(rul_values)])}
    for engine_id, g in test_df.groupby('id'):
        g = g.reset_index(drop=True)
        cycles = g['cycle'].values
        max_cycle = cycles.max()
        feats = g[FEATURE_COLS].values
        if feats.shape[0] < window:
            continue
        final_rul = rul_map.get(engine_id, 0)
        for start in range(0, feats.shape[0] - window + 1, STEP):
            t = start + window - 1
            target = final_rul + (max_cycle - cycles[t])
            target = np.clip(target, 0, clip)
            X_test.append(feats[start:start+window])
            Y_test.append(target)
            engine_map.append(engine_id)
    if len(X_test)==0:
        return np.zeros((0,window,len(FEATURE_COLS))), np.zeros((0,)), []
    return np.stack(X_test), np.array(Y_test, dtype=np.float32), engine_map

X_test_all, Y_test_all, test_engine_map = build_test_windows(test_df, rul_vals, WINDOW, CLIP_RUL)
print("Test windows:", X_test_all.shape)

ns, w, nf = X_train_all.shape
scaler = StandardScaler()
X_flat = X_train_all.reshape(ns*w, nf)
scaler.fit(X_flat)
X_train_all = ((X_flat - scaler.mean_) / (scaler.scale_ + 1e-8)).reshape(ns, w, nf)
if X_test_all.shape[0] > 0:
    nt = X_test_all.shape[0]
    X_test_flat = X_test_all.reshape(nt*w, nf)
    X_test_all = ((X_test_flat - scaler.mean_) / (scaler.scale_ + 1e-8)).reshape(nt, w, nf)

print("Normalization done.")

# Cell 4 — Define CMAPSS dataset path

root = "/content/drive/MyDrive/CMAPSSData"

print("Dataset root:", root)
print("Files:", os.listdir(root))

# Cell 5
from sklearn.model_selection import train_test_split
import numpy as np

engines = np.array(sorted(list(set(train_engine_map))))
print("Total train engines:", len(engines))

train_eng, val_eng = train_test_split(engines, test_size=0.2, random_state=42)

train_idx = [i for i,e in enumerate(train_engine_map) if e in train_eng]
val_idx   = [i for i,e in enumerate(train_engine_map) if e in val_eng]

train_X = X_train_all[train_idx]; train_Y = Y_train_all[train_idx]
val_X   = X_train_all[val_idx];   val_Y   = Y_train_all[val_idx]

print("Train windows (engine-wise):", train_X.shape, train_Y.shape)
print("Val windows (engine-wise):", val_X.shape, val_Y.shape)
print("Test windows:", X_test_all.shape, Y_test_all.shape)

# Cell 6 — Dataset + DataLoader

from torch.utils.data import DataLoader, Dataset

class CMAPSSWindowDataset(Dataset):
    def __init__(self, X, Y, augment=False):
        self.X = X.astype('float32')
        self.Y = Y.astype('float32')
        self.augment = augment

    def augment_window(self, x):
        if np.random.rand() < 0.5:
            x = x + np.random.normal(0, 0.01, size=x.shape)
        if np.random.rand() < 0.25:
            x = x * np.random.uniform(0.95, 1.05)
        return x

    def __getitem__(self, idx):
        x = self.X[idx]
        if self.augment:
            x = self.augment_window(x)

        x = x.transpose(1, 0)
        y = self.Y[idx]
        return torch.tensor(x), torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.Y)

train_ds = CMAPSSWindowDataset(train_X, train_Y, augment=True)
val_ds   = CMAPSSWindowDataset(val_X, val_Y, augment=False)

train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
val_loader   = DataLoader(val_ds, batch_size=64, shuffle=False)

print("Train loader size:", len(train_loader))
print("Val loader size:", len(val_loader))

# Cell 7.0 — DenseNet 1D building blocks (required!)

import torch.nn as nn
import torch

class _DenseLayer1D(nn.Module):
    def __init__(self, in_channels, growth_rate, kernel_size=3):
        super().__init__()
        padding = kernel_size // 2
        self.bn = nn.BatchNorm1d(in_channels)
        self.act = nn.ReLU()
        self.conv = nn.Conv1d(in_channels, growth_rate, kernel_size, padding=padding)

    def forward(self, x):
        out = self.conv(self.act(self.bn(x)))
        return torch.cat([x, out], dim=1)


class DenseBlock1D(nn.Module):
    def __init__(self, in_channels, num_layers, growth_rate):
        super().__init__()
        layers = []
        ch = in_channels
        for _ in range(num_layers):
            layers.append(_DenseLayer1D(ch, growth_rate))
            ch += growth_rate
        self.block = nn.Sequential(*layers)
        self.out_channels = ch

    def forward(self, x):
        return self.block(x)


class Transition1D(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.bn = nn.BatchNorm1d(in_channels)
        self.act = nn.ReLU()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        self.pool = nn.AvgPool1d(kernel_size=2, stride=2)

    def forward(self, x):
        out = self.conv(self.act(self.bn(x)))
        out = self.pool(out)
        return out

# Cell 7 (replace): DenseNet1D + Bi-LSTM + Attention model

import torch.nn as nn
import torch

class Attention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.W = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, 1, bias=False)
    def forward(self, x):
        # x: (B, T, D)
        u = torch.tanh(self.W(x))
        a = torch.softmax(self.v(u), dim=1)
        out = (a * x).sum(dim=1)
        return out, a

class DenseNet1D_LSTM_Attn(nn.Module):
    def __init__(self, in_channels, growth_rate=24, block_layers=[6,6,6],
                 lstm_hidden=128, lstm_layers=2, dropout=0.3, bidirectional=True):
        super().__init__()
        self.init_conv = nn.Conv1d(in_channels, growth_rate*2, kernel_size=7, padding=3)
        ch = growth_rate*2
        blocks = []
        for nl in block_layers:
            db = DenseBlock1D(ch, nl, growth_rate)
            blocks.append(db)
            ch = db.out_channels
            tr = Transition1D(ch, max(ch//2, 16))
            blocks.append(tr)
            ch = max(ch//2, 16)
        self.features = nn.Sequential(*blocks)
        self.bidirectional = bidirectional
        self.lstm = nn.LSTM(input_size=ch, hidden_size=lstm_hidden, num_layers=lstm_layers,
                            batch_first=True, bidirectional=bidirectional, dropout=dropout)
        att_dim = lstm_hidden * (2 if bidirectional else 1)
        self.att = Attention(att_dim)
        self.regressor = nn.Sequential(
            nn.Linear(att_dim, 128), nn.ReLU(), nn.Dropout(dropout), nn.Linear(128,1)
        )

    def forward(self, x):
        # x: (B, C, L)
        out = self.init_conv(x)
        out = self.features(out)
        out = out.permute(0,2,1)
        lstm_out, _ = self.lstm(out)
        att_vec, att_w = self.att(lstm_out)
        pred = self.regressor(att_vec).squeeze(1)
        return pred

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
in_channels = train_X.shape[2]
model = DenseNet1D_LSTM_Attn(in_channels=in_channels, lstm_hidden=128, lstm_layers=2, dropout=0.3).to(device)
print(model)

# Cell 8
import numpy as np

def nasa_score(y_true, y_pred):
    diff = y_pred - y_true
    score = np.where(diff < 0, np.exp(-diff/13.0)-1.0, np.exp(diff/10.0)-1.0)
    return np.sum(score)

def rmse(y_true, y_pred):
    return np.sqrt(np.mean((y_pred - y_true)**2))

def mae(y_true,y_pred):
    return np.mean(np.abs(y_pred-y_true))

root = "/content/drive/MyDrive/CMAPSSData"

# Cell 9 (IMPROVED TRAINING LOOP + SMOOTH PLOTTING)

import torch
import torch.optim as optim
import time
from tqdm import tqdm
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter

# ==========================
# IMPROVED TRAINING SETTINGS
# ==========================
LR = 5e-4            # smoother learning
EPOCHS = 120         # train longer
PATIENCE = 12        # allow more epochs before stopping
CLIP = 2.0           # safe gradient clipping

use_gpu = torch.cuda.is_available()
device = torch.device("cuda" if use_gpu else "cpu")

print("Training on:", device)

# AMP setup
if use_gpu:
    from torch.amp import GradScaler, autocast
    scaler = GradScaler("cuda")
else:
    autocast = torch.no_grad
    scaler = None

# Optimizer + Better scheduler
optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='min',
    patience=4,
    factor=0.3,
    min_lr=1e-6
)

criterion = nn.HuberLoss(delta=1.0)

# Track performance
best_val_loss = float('inf')
no_improve = 0

history = {"train_loss": [], "val_loss": []}

# ==========================
#       TRAINING LOOP
# ==========================
for epoch in range(1, EPOCHS + 1):
    t0 = time.time()
    model.train()

    train_loss = 0.0
    ntrain = 0

    pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS} (train)", leave=False)

    for xb, yb in pbar:
        xb = xb.to(device).float()
        yb = yb.to(device).float()

        optimizer.zero_grad()

        if use_gpu:
            with autocast("cuda"):
                pred = model(xb)
                loss = criterion(pred, yb)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            scaler.step(optimizer)
            scaler.update()

        else:
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            optimizer.step()

        train_loss += loss.item() * xb.size(0)
        ntrain += xb.size(0)
        pbar.set_postfix({"loss": f"{train_loss/ntrain:.4f}"})

    train_epoch_loss = train_loss / ntrain
    history["train_loss"].append(train_epoch_loss)

    # ======================
    #       VALIDATION
    # ======================
    model.eval()
    val_loss = 0.0
    nval = 0

    with torch.no_grad():
        for xb, yb in val_loader:
            xb = xb.to(device).float()
            yb = yb.to(device).float()

            pred = model(xb)
            loss = criterion(pred, yb)

            val_loss += loss.item() * xb.size(0)
            nval += xb.size(0)

    val_epoch_loss = val_loss / nval
    history["val_loss"].append(val_epoch_loss)

    scheduler.step(val_epoch_loss)

    elapsed = time.time() - t0
    print(f"Epoch {epoch:03d} | Train: {train_epoch_loss:.4f} | Val: {val_epoch_loss:.4f} | {elapsed:.1f}s")

    # save best model
    if val_epoch_loss < best_val_loss:
        best_val_loss = val_epoch_loss
        no_improve = 0
        torch.save(model.state_dict(), "best_cmapss_fd004_tuned.pth")
        print("  ✔ New best model saved.")
    else:
        no_improve += 1

    # EARLY STOPPING
    if no_improve >= PATIENCE:
        print("Early stopping triggered.")
        break

# ==========================
#   SMOOTH TRAINING CURVES
# ==========================

train_smooth = savgol_filter(history["train_loss"], 9, 3) if len(history["train_loss"]) >= 9 else history["train_loss"]
val_smooth = savgol_filter(history["val_loss"], 9, 3) if len(history["val_loss"]) >= 9 else history["val_loss"]

plt.figure(figsize=(8,5))
plt.plot(train_smooth, label="Train Loss (Smoothed)", linewidth=2)
plt.plot(val_smooth, label="Validation Loss (Smoothed)", linewidth=2)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("FD004 DenseNet+LSTM Training Curve (Smoothed)")
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend()
plt.show()

# Cell 9.1 — Hyperparameter tuning with Optuna for FD004

!pip install optuna --quiet

import optuna
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler

print("Optuna Version:", optuna.__version__)

TUNE_EPOCHS = 3

def create_model(trial):
    growth_rate = trial.suggest_int("growth_rate", 12, 32)
    lstm_hidden = trial.suggest_int("lstm_hidden", 64, 256)
    dropout = trial.suggest_float("dropout", 0.1, 0.5)
    lstm_layers = trial.suggest_int("lstm_layers", 1, 3)

    block_layers = [
        trial.suggest_int("block1", 3, 8),
        trial.suggest_int("block2", 3, 8),
        trial.suggest_int("block3", 3, 8)
    ]

    model = DenseNet1D_LSTM_Attn(
        in_channels=train_X.shape[2],
        growth_rate=growth_rate,
        block_layers=block_layers,
        lstm_hidden=lstm_hidden,
        lstm_layers=lstm_layers,
        dropout=dropout,
        bidirectional=True
    ).to(device)

    return model


def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss = 0
    n = 0

    for xb, yb in loader:
        xb = xb.to(device).float()
        yb = yb.to(device).float()

        optimizer.zero_grad()
        pred = model(xb)
        loss = criterion(pred, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()

        total_loss += loss.item() * xb.size(0)
        n += xb.size(0)

    return total_loss / n


def validate(model, loader, criterion):
    model.eval()
    total_loss = 0
    n = 0

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device).float()
            yb = yb.to(device).float()
            pred = model(xb)
            loss = criterion(pred, yb)
            total_loss += loss.item() * xb.size(0)
            n += xb.size(0)

    return total_loss / n


def objective(trial):
    model = create_model(trial)
    lr = trial.suggest_loguniform("lr", 1e-4, 3e-3)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    criterion = nn.HuberLoss(delta=1.0)

    for epoch in range(TUNE_EPOCHS):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer)
        val_loss = validate(model, val_loader, criterion)

        trial.report(val_loss, epoch)

        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()

    return val_loss


study = optuna.create_study(
    study_name="FD004_DenseNet_LSTM_Tuning",
    direction="minimize"
)

study.optimize(objective, n_trials=20, timeout=3600)

print("\n===== BEST HYPERPARAMETERS FOUND =====")
print(study.best_params)
print("Best Validation Loss:", study.best_value)

# Functions to load FD004 raw files

import pandas as pd
import numpy as np

def load_fd(path):
    """
    Loads CMAPSS train/test data text file.
    Drops extra empty columns automatically.
    """
    df = pd.read_csv(path, sep=r"\s+", header=None)

    df = df.drop(columns=[c for c in df.columns if df[c].isna().all()])

    df.columns = (
        ["engine", "cycle"] +
        [f"op{i}" for i in range(1, 4)] +
        [f"sensor{i}" for i in range(1, 22)]
    )
    return df


def load_rul(path):
    """
    Loads RUL file (one value per test engine)
    """
    df = pd.read_csv(path, sep=r"\s+", header=None)
    return df.values.flatten()

# Cell 9.5 — Build TEST dataset + loader for FD004 (CLEAN + FIXED)

print("Preparing test windows...")

test_fd = sorted(glob.glob(os.path.join(root, "test_FD004.txt")))
rul_fd  = sorted(glob.glob(os.path.join(root, "RUL_FD004.txt")))

if len(test_fd) == 0:
    print("No test files found.")
    test_loader = None

else:
    test_data_raw = load_cmapss_file(test_fd[0])
    test_rul_raw  = np.loadtxt(rul_fd[0]).astype(int)

    print("Test raw:", test_data_raw.shape)
    print("RUL raw length:", len(test_rul_raw))

    test_X, test_Y, test_engine_map = build_test_windows(
        test_data_raw,
        test_rul_raw,
        window=WINDOW,
        clip=CLIP_RUL
    )

    print("Test windows:", test_X.shape)

    test_ds = CMAPSSWindowDataset(test_X, test_Y, augment=False)
    test_loader = DataLoader(test_ds, batch_size=128, shuffle=False)

    print("Test loader ready:", len(test_loader))

# Cell 10 — Evaluate tuned best model (FIXED)

if test_loader is None:
    print("No test windows prepared.")

else:
    print("Loading best tuned FD004 model...")
    model.load_state_dict(torch.load("best_cmapss_fd004_tuned.pth", map_location=device))
    model.eval()

    preds = []
    trues = []
    eng_ids = []

    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(device).float()
            out = model(xb).cpu().numpy().flatten()

            preds.append(out)
            trues.append(yb.numpy().flatten())

    preds = np.concatenate(preds)
    trues = np.concatenate(trues)

    print("Evaluation completed.")
    print("Shapes:", preds.shape, trues.shape)

# Cell 13 — ENGINE-WISE SCORING

df = pd.DataFrame({
    "engine": test_engine_map,
    "true": trues,
    "pred": preds,
})

eng_mean = df.groupby("engine").mean().reset_index()

y_true_eng = eng_mean["true"].values
y_pred_eng = eng_mean["pred"].values

print("====== ENGINE-WISE EVALUATION ======")
print("Engine-wise RMSE:", rmse(y_true_eng, y_pred_eng))
print("Engine-wise MAE:", mae(y_true_eng, y_pred_eng))
print("Engine-wise NASA score:", nasa_score(y_true_eng, y_pred_eng))

"""Training vs Validation Loss Curve"""

plt.figure(figsize=(7,5))
plt.plot(history["train_loss"], label="Train Loss", linewidth=2)
plt.plot(history["val_loss"], label="Val Loss", linewidth=2)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training vs Validation Loss (FD004)")
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend()
plt.show()

"""True vs Predicted RUL (Engine-wise Scatter Plot)"""

plt.figure(figsize=(7,7))
plt.scatter(y_true_eng, y_pred_eng, alpha=0.7, s=60)
plt.plot([0, max(y_true_eng)], [0, max(y_true_eng)], 'r--', label="Ideal Line")
plt.xlabel("True RUL")
plt.ylabel("Predicted RUL")
plt.title("Engine-wise True vs Predicted RUL (FD004)")
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend()
plt.show()

"""Prediction Error Distribution (Histogram)"""

errors = y_pred_eng - y_true_eng

plt.figure(figsize=(7,5))
plt.hist(errors, bins=25, alpha=0.8)
plt.axvline(0, color='red', linestyle='--', linewidth=2)
plt.title("Prediction Error Distribution (Predicted − True RUL)")
plt.xlabel("Error")
plt.ylabel("Frequency")
plt.grid(True, linestyle="--", alpha=0.6)
plt.show()

"""RUL Curve for One Engine (Sequential Plot)"""

engine_id_to_plot = df["engine"].unique()[0]  # first engine in test set
idx = (df["engine"] == engine_id_to_plot)

plt.figure(figsize=(10,4))
plt.plot(df[idx]["true"].values, label="True RUL", linewidth=2)
plt.plot(df[idx]["pred"].values, label="Predicted RUL", linewidth=2)
plt.xlabel("Window Index")
plt.ylabel("RUL")
plt.title(f"RUL Curve for Engine {engine_id_to_plot}")
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend()
plt.show()
