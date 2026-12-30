import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
import random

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

