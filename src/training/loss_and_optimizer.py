import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize
from sklearn.metrics import cohen_kappa_score

class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, reduction="mean"):
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction="none")
        pt = torch.exp(-ce_loss)
        focal_loss = ((1.0 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean() if self.reduction == "mean" else focal_loss.sum()

class OptimizedRounder:
    def __init__(self):
        self.coef_ = [0.5, 1.5, 2.5, 3.5]

    def _kappa_loss(self, coef, x, y):
        x_p = np.copy(x)
        for i, pred in enumerate(x_p):
            if pred < coef[0]: x_p[i] = 0
            elif pred < coef[1]: x_p[i] = 1
            elif pred < coef[2]: x_p[i] = 2
            elif pred < coef[3]: x_p[i] = 3
            else: x_p[i] = 4
        return -cohen_kappa_score(y, x_p, weights="quadratic")

    def fit(self, x, y):
        res = minimize(self._kappa_loss, self.coef_, args=(x, y), method="Nelder-Mead", options={"maxiter": 500})
        self.coef_ = sorted(list(res.x))

    def predict(self, x):
        res = np.zeros(len(x), dtype=int)
        for i, pred in enumerate(x):
            if pred < self.coef_[0]: res[i] = 0
            elif pred < self.coef_[1]: res[i] = 1
            elif pred < self.coef_[2]: res[i] = 2
            elif pred < self.coef_[3]: res[i] = 3
            else: res[i] = 4
        return res