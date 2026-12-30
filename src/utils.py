import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
import random
from torch.utils.data import DataLoader, TensorDataset
import copy
import json
import os
from datetime import datetime


def build_rolling_windows(df, units, rep_feat, window_size):
  X, y = [], []
  
  for uid in units :
    unit_data = df[df['unit_number'] == uid].sort_values ('time_in_cycles')

    features = unit_data[rep_feat].values
    rul = unit_data['RUL'].values

    for start in range (len(unit_data) - window_size + 1) :
      end = start + window_size
      X.append(features[start:end])
      y.append(rul[end - 1])
  return np.array(X, dtype= np.float32), np.array(y, dtype= np.float32)


def build_test_windows(df, rep_feat, window_size):
    X, y = [], []

    for unit_id in df['unit_number'].unique():
        unit_data = df[df['unit_number'] == unit_id].sort_values('time_in_cycles')

        features = unit_data[rep_feat].values
        rul = unit_data['RUL'].values

        X_test.append(features[-window_size:])
        y_test.append(rul[-1])                 

    return np.array(X, dtype= np.float32) ,np.array(y, dtype= np.float32)


class AsymmetricSmoothL1Loss(nn.Module):
    def __init__(self, beta=10.0, late_weight=2.0, early_weight=1.0):
        super().__init__()
        self.beta = float(beta)
        self.late_weight = float(late_weight)
        self.early_weight = float(early_weight)

    def forward(self, y_pred, y_true):

        base_loss = F.smooth_l1_loss(y_pred, y_true, beta=self.beta, reduction="none")
        d = y_pred - y_true
        weights = self.early_weight + (self.late_weight - self.early_weight) * (d >= 0).to(d.dtype)
        return (weights * base_loss).mean()



def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def nasa_score (y_true, y_pred):
    d = y_pred - y_true
    error = np.where (d<0, np.exp(-d/13.0)-1.0 , np.exp(d/10.0)-1.0)
    return float(np.sum(error))


def make_dataloaders(X_train, y_train, X_val, y_val, X_test, y_test, batch_size=64, seed=42):
    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=True,
        generator=g,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)),
        batch_size=batch_size,
        shuffle=False,
    )
    test_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test)),
        batch_size=batch_size,
        shuffle=False,
    )
    return train_loader, val_loader, test_loader

class EarlyStopping:

    def __init__(self, patience=15, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_weights = None
        self.best_loss = float('inf')
        self.early_stop = False
        self.best_optimizer_state = None

    def __call__ (self, val_loss, model, optimizer):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.best_weights = copy.deepcopy(model.state_dict())
            self.best_optimizer_state = copy.deepcopy(optimizer.state_dict())
        else:
            self.counter += 1
            if self.counter >= self.patience :
              self.early_stop = True


def save_run(save_dir, dataset_id, model_weights, optimizer_state, config, features, metrics):
    
    os.makedirs(save_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    nasa_int = int(round(metrics["NASA_Score"]))
    tag = f"gru_{dataset_id.lower()}_cap{config['rul_cap']}_nasa{nasa_int}_{timestamp}"

    pt_path = os.path.join(save_dir, f"{tag}.pt")
    json_path = os.path.join(save_dir, f"{tag}.json")

    checkpoint = {
        "run_id": tag,
        "dataset": dataset_id,
        "state_dict": model_weights,
        "optimizer_state_dict": optimizer_state,
        "config": config,
        "features": features,
        "metrics": metrics,
    }
    torch.save(checkpoint, pt_path)

    summary = {
        k: v for k, v in checkpoint.items() 
        if k not in ("state_dict", "optimizer_state_dict")}
        
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved: {pt_path}")
    print(f"Saved: {json_path}")
