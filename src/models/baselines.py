"""Unsupervised detector baselines (fit on normal, higher score = more anomalous).

PCA reconstruction, Isolation Forest, One-Class SVM, and a dense (non-temporal)
autoencoder - all operate per-window, to contrast with the temporal TCN-AE.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM

from src.config import get_device


class PCADetector:
    def __init__(self, n_components: float = 0.95):
        self.pca = PCA(n_components=n_components)

    def fit(self, Xn: np.ndarray):
        self.pca.fit(Xn); return self

    def score(self, X: np.ndarray) -> np.ndarray:
        rec = self.pca.inverse_transform(self.pca.transform(X))
        return ((X - rec) ** 2).sum(axis=1)


class IFDetector:
    def __init__(self, seed: int = 42):
        self.m = IsolationForest(n_estimators=200, random_state=seed)

    def fit(self, Xn: np.ndarray):
        self.m.fit(Xn); return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return -self.m.score_samples(X)


class OCSVMDetector:
    def __init__(self, nu: float = 0.05):
        self.m = OneClassSVM(nu=nu, gamma="scale")

    def fit(self, Xn: np.ndarray):
        self.m.fit(Xn); return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return -self.m.decision_function(X)


class _MLPAE(nn.Module):
    def __init__(self, d: int, h: int = 64, latent: int = 16):
        super().__init__()
        # bottleneck rule (src/models/train.py:latent_for): for low-dimensional inputs a
        # 64-unit hidden layer and a 16-D latent would exceed the input width and let
        # the AE learn the identity; shrink both. d > 16 keeps the published sizes.
        if d <= latent:
            latent, h = max(2, d // 2), 4 * d
        self.enc = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, latent), nn.ReLU())
        self.dec = nn.Sequential(nn.Linear(latent, h), nn.ReLU(), nn.Linear(h, d))

    def forward(self, x):
        return self.dec(self.enc(x))


class DenseAEDetector:
    def __init__(self, epochs: int = 60, lr: float = 1e-3, seed: int = 42):
        self.epochs, self.lr, self.seed = epochs, lr, seed
        self.dev = get_device()

    def fit(self, Xn: np.ndarray):
        torch.manual_seed(self.seed)
        self.m = _MLPAE(Xn.shape[1]).to(self.dev)
        opt = torch.optim.Adam(self.m.parameters(), lr=self.lr)
        lf = nn.MSELoss()
        X = torch.tensor(Xn, dtype=torch.float32, device=self.dev)
        self.m.train()
        for _ in range(self.epochs):
            opt.zero_grad(); loss = lf(self.m(X), X); loss.backward(); opt.step()
        self.m.eval(); return self

    def score(self, X: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            xt = torch.tensor(X, dtype=torch.float32, device=self.dev)
            return ((xt - self.m(xt)) ** 2).sum(dim=1).cpu().numpy()


def all_detectors(seed: int = 42) -> dict:
    return {"PCA": PCADetector(), "IsolationForest": IFDetector(seed),
            "OCSVM": OCSVMDetector(), "DenseAE": DenseAEDetector(seed=seed)}
