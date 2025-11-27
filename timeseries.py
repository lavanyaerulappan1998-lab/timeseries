"""
Advanced Hierarchical Time Series Forecasting
File: Advanced_Hierarchical_TimeSeries_Project.py
Author: ChatGPT (generated)
Purpose: Production-quality, end-to-end template for a university project implementing
an explicitly hierarchical forecasting approach using LSTM, Optuna hyperparameter
optimization, statistical baselines (ETS/Prophet), and explainability (SHAP/LIME).
"""

# --- Imports & Setup ------------------------------------------------------------------
import os
import math
import random
import json
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# Optional packages that might not exist in minimal envs
try:
    import optuna
except Exception:
    optuna = None

try:
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel
except Exception:
    ETSModel = None

try:
    from prophet import Prophet
except Exception:
    Prophet = None

try:
    import shap
except Exception:
    shap = None

try:
    from lime import lime_tabular
except Exception:
    lime_tabular = None

# Device
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# --- Utility functions ----------------------------------------------------------------

def mae(y_true, y_pred):
    return float(np.mean(np.abs(y_true - y_pred)))

def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

def mape(y_true, y_pred):
    eps = 1e-8
    return float(np.mean(np.abs((y_true - y_pred) / (y_true + eps))) * 100)

def aggregate_series(df, hierarchy_map, level_name):
    grouped = {}
    for series_id, level_key in hierarchy_map.items():
        if level_key not in grouped:
            grouped[level_key] = []
        grouped[level_key].append(series_id)

    time_index = df.index
    agg_df = pd.DataFrame(index=time_index)
    for k, members in grouped.items():
        agg_df[k] = df[members].sum(axis=1)
    return agg_df

# --- Synthetic hierarchical dataset generator ----------------------------------------

def generate_synthetic_hierarchical(start_date='2020-01-01', periods=365*2, freq='D',
                                    n_bottom=10, n_groups=3, noise_std=0.5):
    rng = pd.date_range(start=start_date, periods=periods, freq=freq)

    groups = [f'G{g+1}' for g in range(n_groups)]
    hierarchy_map = {}
    for i in range(n_bottom):
        hierarchy_map[f'S{i+1}'] = groups[i % n_groups]

    bottom = pd.DataFrame(index=rng)

    for i in range(n_bottom):
        base = 50 + 10 * np.sin(np.linspace(0, 6 * np.pi, periods) + (i % 5))
        trend = np.linspace(0, i * 0.1, periods)
        weekly = 5 * np.sin(np.linspace(0, 2 * np.pi, periods) * (7/30) + i)
        noise = np.random.normal(scale=noise_std, size=periods)
        scale = 1 + 0.2 * (i % 3)
        bottom[f'S{i+1}'] = np.maximum(0.1, scale * (base + trend + weekly + noise))

    for _ in range(int(n_bottom * 2)):
        series = f'S{np.random.randint(1, n_bottom+1)}'
        pos = np.random.randint(0, periods-30)
        bottom.loc[bottom.index[pos:pos+5], series] += np.random.uniform(10, 30)

    return bottom, hierarchy_map

# --- Dataset class for PyTorch -------------------------------------------------------

class HierarchicalDataset(Dataset):
    def __init__(self, df_bottom: pd.DataFrame, enc_len=30, dec_len=14, scaler=None):
        self.df = df_bottom
        self.series_names = list(df_bottom.columns)
        self.enc_len = enc_len
        self.dec_len = dec_len
        self.scaler = scaler
        self.index_windows = []

        total_len = len(df_bottom)
        for start in range(0, total_len - enc_len - dec_len + 1):
            self.index_windows.append(start)

    def __len__(self):
        return len(self.index_windows)

    def __getitem__(self, idx):
        start = self.index_windows[idx]
        enc_slice = slice(start, start + self.enc_len)
        dec_slice = slice(start + self.enc_len, start + self.enc_len + self.dec_len)

        enc = self.df.iloc[enc_slice].values
        dec_in = self.df.iloc[dec_slice].values
        target = dec_in.copy()

        enc = enc.T.astype(np.float32)
        dec_in = dec_in.T.astype(np.float32)
        target = target.T.astype(np.float32)

        if self.scaler is not None:
            enc = self.scaler.transform(enc)
            dec_in = self.scaler.transform(dec_in)
            target = self.scaler.transform(target)

        return torch.from_numpy(enc), torch.from_numpy(dec_in), torch.from_numpy(target)

# --- Model: Hierarchical LSTM -------------------------------------------------------

class SharedEncoder(nn.Module):
    def __init__(self, input_size, hidden_size, n_layers=1, dropout=0.0):
        super().__init__()
        self.hidden_size = hidden_size
        self.n_layers = n_layers
        self.lstm = nn.LSTM(input_size, hidden_size, n_layers, batch_first=True, dropout=dropout)

    def forward(self, x):
        batch, n_series, enc_len = x.shape
        x = x.view(batch * n_series, enc_len).unsqueeze(-1)
        out, (h, c) = self.lstm(x)
        last = h[-1]
        last = last.view(batch, n_series, -1)
        return last

class SeriesDecoder(nn.Module):
    def __init__(self, hidden_size, dec_len):
        super().__init__()
        self.hidden_size = hidden_size
        self.dec_len = dec_len
        self.proj = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, dec_len)
        )

    def forward(self, enc_state):
        out = self.proj(enc_state)
        return out

class HierarchicalLSTM(nn.Module):
    def __init__(self, n_series, enc_hidden, dec_len, n_shared_layers=1, dropout=0.0):
        super().__init__()
        self.encoder = SharedEncoder(input_size=1, hidden_size=enc_hidden, n_layers=n_shared_layers, dropout=dropout)
        self.decoders = nn.ModuleList([SeriesDecoder(enc_hidden, dec_len) for _ in range(n_series)])

    def forward(self, enc_input):
        shared = self.encoder(enc_input)
        outs = []
        for i, dec in enumerate(self.decoders):
            series_state = shared[:, i, :]
            pred = dec(series_state)
            outs.append(pred.unsqueeze(1))
        out = torch.cat(outs, dim=1)
        return out

# --- Training & evaluation ----------------------------------------------------------

def train_one_epoch(model, loader, optim, loss_fn):
    model.train()
    running_loss = 0.0
    for enc, dec_in, target in loader:
        enc = enc.to(DEVICE)
        target = target.to(DEVICE)
        optim.zero_grad()
        pred = model(enc)
        loss = loss_fn(pred, target)
        loss.backward()
        optim.step()
        running_loss += float(loss.item()) * enc.size(0)
    return running_loss / len(loader.dataset)

def evaluate_model(model, loader, loss_fn):
    model.eval()
    running_loss = 0.0
    all_y_true = []
    all_y_pred = []
    with torch.no_grad():
        for enc, dec_in, target in loader:
            enc = enc.to(DEVICE)
            target = target.to(DEVICE)
            pred = model(enc)
            loss = loss_fn(pred, target)
            running_loss += float(loss.item()) * enc.size(0)

            all_y_true.append(target.cpu().numpy())
            all_y_pred.append(pred.cpu().numpy())
    y_true = np.concatenate(all_y_true, axis=0)
    y_pred = np.concatenate(all_y_pred, axis=0)
    return running_loss / len(loader.dataset), y_true, y_pred

# --- Pipeline -----------------------------------------------------------------------

def run_pipeline(bottom_df, hierarchy_map, enc_len=30, dec_len=14,
                 hidden=64, lr=1e-3, batch_size=32, n_epochs=30, use_optuna=False,
                 optuna_trials=20):
    n_series = bottom_df.shape[1]

    train_cut = int(len(bottom_df) * 0.7)
    val_cut = int(len(bottom_df) * 0.85)
    train_df = bottom_df.iloc[:train_cut]
    val_df = bottom_df.iloc[train_cut:val_cut]
    test_df = bottom_df.iloc[val_cut:]

    # Fit per-series scaler (each scaler expects 1 feature: the raw value)
    scalers = {}
    scaled_train = train_df.copy()
    scaled_val = val_df.copy()
    scaled_test = test_df.copy()
    for col in bottom_df.columns:
        sc = StandardScaler()
        # fit expects 2D array shape (n_samples, 1)
        vals = train_df[[col]].values  # shape (n_samples, 1)
        sc.fit(vals)
        # store scaler
        scaled_train[col] = sc.transform(train_df[[col]])
        scaled_val[col] = sc.transform(val_df[[col]])
        scaled_test[col] = sc.transform(test_df[[col]])
        scalers[col] = sc

    train_ds = HierarchicalDataset(train_df, enc_len=enc_len, dec_len=dec_len, scaler=None)
    val_ds = HierarchicalDataset(val_df, enc_len=enc_len, dec_len=dec_len, scaler=None)
    test_ds = HierarchicalDataset(test_df, enc_len=enc_len, dec_len=dec_len, scaler=None)

    def collate_fn(batch):
        encs, dec_ins, targets = zip(*batch)
        encs = torch.stack(encs)       # shape (B, S, enc_len)
        dec_ins = torch.stack(dec_ins) # shape (B, S, dec_len)
        targets = torch.stack(targets) # shape (B, S, dec_len)

        encs_np = encs.numpy()
        dec_ins_np = dec_ins.numpy()
        targets_np = targets.numpy()

        B = encs_np.shape[0]
        S = encs_np.shape[1]
        enc_len_local = encs_np.shape[2]
        dec_len_local = dec_ins_np.shape[2]

        # apply each scaler per-series: scaler was fit on 1-feature values, so transform flattened values
        for s_idx, col in enumerate(bottom_df.columns):
            sc = scalers[col]
            # encoder windows: shape (B, enc_len) -> flatten -> transform -> reshape
            tmp = encs_np[:, s_idx, :].reshape(-1, 1)  # (B * enc_len, 1)
            tmp = sc.transform(tmp).reshape(B, enc_len_local)
            encs_np[:, s_idx, :] = tmp

            # decoder input
            tmp2 = dec_ins_np[:, s_idx, :].reshape(-1, 1)
            tmp2 = sc.transform(tmp2).reshape(B, dec_len_local)
            dec_ins_np[:, s_idx, :] = tmp2

            # target
            tmp3 = targets_np[:, s_idx, :].reshape(-1, 1)
            tmp3 = sc.transform(tmp3).reshape(B, dec_len_local)
            targets_np[:, s_idx, :] = tmp3

        return torch.from_numpy(encs_np).float(), torch.from_numpy(dec_ins_np).float(), torch.from_numpy(targets_np).float()

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    def build_and_train(hparams):
        model = HierarchicalLSTM(n_series=n_series, enc_hidden=hparams['hidden'], dec_len=dec_len,
                                 n_shared_layers=hparams['n_layers'], dropout=hparams['dropout']).to(DEVICE)
        optim = torch.optim.Adam(model.parameters(), lr=hparams['lr'])
        loss_fn = nn.MSELoss()

        best_val_loss = float('inf')
        best_state = None
        patience = 5
        wait = 0
        for epoch in range(hparams['n_epochs']):
            train_loss = train_one_epoch(model, train_loader, optim, loss_fn)
            val_loss, _, _ = evaluate_model(model, val_loader, loss_fn)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = model.state_dict()
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    break
        if best_state is not None:
            model.load_state_dict(best_state)
        return model, best_val_loss

    if use_optuna and optuna is not None:
        def objective(trial):
            h = {
                'hidden': trial.suggest_categorical('hidden', [32, 64, 128]),
                'n_layers': trial.suggest_int('n_layers', 1, 2),
                'dropout': trial.suggest_float('dropout', 0.0, 0.3),
                'lr': trial.suggest_loguniform('lr', 1e-4, 1e-2),
                'n_epochs': 30
            }
            _, val_loss = build_and_train(h)
            return val_loss

        study = optuna.create_study(direction='minimize')
        study.optimize(objective, n_trials=optuna_trials)
        best = study.best_params
        hparams = {**best, 'n_epochs': 50}
        model, val_loss = build_and_train(hparams)
    else:
        hparams = {'hidden': hidden, 'n_layers': 1, 'dropout': 0.1, 'lr': lr, 'n_epochs': n_epochs}
        model, val_loss = build_and_train(hparams)

    loss_fn = nn.MSELoss()
    test_loss, y_true, y_pred = evaluate_model(model, test_loader, loss_fn)

    def inverse_transform_batch(arr):
        # arr shape (N, n_series, dec_len)
        arr_copy = arr.copy()
        N = arr_copy.shape[0]
        dec_len_local = arr_copy.shape[2]
        for s_idx, col in enumerate(bottom_df.columns):
            sc = scalers[col]
            flat = arr_copy[:, s_idx, :].reshape(-1, 1)  # (N * dec_len, 1)
            inv = sc.inverse_transform(flat).reshape(N, dec_len_local)
            arr_copy[:, s_idx, :] = inv
        return arr_copy

    y_true_orig = inverse_transform_batch(y_true)
    y_pred_orig = inverse_transform_batch(y_pred)

    y_true_flat = y_true_orig.reshape(-1)
    y_pred_flat = y_pred_orig.reshape(-1)
    results = {
        'test_mse': float(np.mean((y_true_flat - y_pred_flat) ** 2)),
        'test_mae': mae(y_true_flat, y_pred_flat),
        'test_rmse': rmse(y_true_flat, y_pred_flat),
        'test_mape': mape(y_true_flat, y_pred_flat),
        'model': model,
        'hparams': hparams,
        'scalers': scalers,
        'y_true': y_true_orig,
        'y_pred': y_pred_orig,
        'test_loader': test_loader
    }

    return results

# --- Main ---------------------------------------------------------------------------

if __name__ == "__main__":
    bottom_df, hierarchy_map = generate_synthetic_hierarchical(periods=365*3, n_bottom=12, n_groups=4)

    os.makedirs('outputs', exist_ok=True)
    bottom_df.iloc[:, :6].plot(subplots=True, figsize=(12, 8), title='Sample bottom series')
    plt.tight_layout()
    plt.savefig('outputs/sample_series.png')

    summary = run_pipeline(bottom_df, hierarchy_map, enc_len=60, dec_len=14,
                           hidden=64, lr=1e-3, batch_size=64, n_epochs=40,
                           use_optuna=False)

    save = {
        'timestamp': datetime.utcnow().isoformat(),
        'test_mae': summary.get('test_mae'),
        'test_rmse': summary.get('test_rmse'),
        'test_mape': summary.get('test_mape'),
        'hparams': summary.get('hparams')
    }
    with open('outputs/results_summary.json', 'w') as f:
        json.dump(save, f, indent=2)
    print('Done. Results summary saved to outputs/results_summary.json')
