"""Forecasting models.

All models are trained on an asinh-transformed price (variance stabilising and well defined
for the negative prices that are now common in France), then mapped back with sinh.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LassoLarsIC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class AsinhScaler:
    """y -> asinh((y - median) / mad) as in Uniejewski et al. (2018)."""

    def fit(self, y: np.ndarray) -> AsinhScaler:
        self.med = float(np.median(y))
        self.mad = float(np.median(np.abs(y - self.med))) or 1.0
        z = self.transform(y)
        self.zmin, self.zmax = float(z.min()), float(z.max())
        return self

    def transform(self, y: np.ndarray) -> np.ndarray:
        return np.arcsinh((y - self.med) / self.mad)

    def inverse(self, z: np.ndarray) -> np.ndarray:
        # clip to a slightly widened training range: sinh explodes on extrapolation
        z = np.clip(z, self.zmin - 0.5, self.zmax + 0.5)
        return np.sinh(z) * self.mad + self.med


class LEAR:
    """Lasso-estimated autoregressive model, one model per delivery hour (LassoLarsIC/AIC)."""

    name = "lear"

    def fit(self, X: pd.DataFrame, y: pd.Series) -> LEAR:
        self.cols = [c for c in X.columns if c not in ("hour",)]
        self.sc = AsinhScaler().fit(y.to_numpy())
        z = self.sc.transform(y.to_numpy())
        self.models = {}
        for h in range(24):
            m = (X["hour"] == h).to_numpy()
            pipe = make_pipeline(StandardScaler(), LassoLarsIC(criterion="aic"))
            pipe.fit(X.loc[m, self.cols].to_numpy(), z[m])
            self.models[h] = pipe
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        out = np.empty(len(X))
        for h, pipe in self.models.items():
            m = (X["hour"] == h).to_numpy()
            if m.any():
                out[m] = pipe.predict(X.loc[m, self.cols].to_numpy())
        return self.sc.inverse(out)


class GBM:
    """LightGBM point forecast (L1 loss) plus quantile models for P10 / P50 / P90."""

    name = "lgbm"
    quantiles = (0.1, 0.5, 0.9)

    def __init__(self, n_estimators: int = 600, seed: int = 0):
        self.params = dict(n_estimators=n_estimators, learning_rate=0.03, num_leaves=31,
                           min_child_samples=40, subsample=0.8, subsample_freq=1,
                           colsample_bytree=0.8, random_state=seed, verbose=-1)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> GBM:
        self.sc = AsinhScaler().fit(y.to_numpy())
        z = self.sc.transform(y.to_numpy())
        self.point = lgb.LGBMRegressor(objective="l1", **self.params).fit(X, z)
        self.q = {a: lgb.LGBMRegressor(objective="quantile", alpha=a, **self.params).fit(X, z)
                  for a in self.quantiles}
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.sc.inverse(self.point.predict(X))

    def predict_quantiles(self, X: pd.DataFrame) -> pd.DataFrame:
        qs = {f"q{int(a * 100)}": self.sc.inverse(m.predict(X)) for a, m in self.q.items()}
        out = pd.DataFrame(qs, index=X.index)
        # enforce monotone quantiles (no crossing)
        out[:] = np.sort(out.to_numpy(), axis=1)
        return out


class MLP:
    """Feed-forward neural network in PyTorch (optional dependency `ptml[dl]`)."""

    name = "mlp"

    def __init__(self, hidden: int = 128, epochs: int = 40, lr: float = 1e-3, seed: int = 0):
        self.hidden, self.epochs, self.lr, self.seed = hidden, epochs, lr, seed

    def fit(self, X: pd.DataFrame, y: pd.Series) -> MLP:
        import torch
        from torch import nn

        torch.manual_seed(self.seed)
        self.xs = StandardScaler().fit(X.to_numpy())
        self.sc = AsinhScaler().fit(y.to_numpy())
        xt = torch.tensor(self.xs.transform(X.to_numpy()), dtype=torch.float32)
        yt = torch.tensor(self.sc.transform(y.to_numpy()), dtype=torch.float32).unsqueeze(1)
        self.net = nn.Sequential(
            nn.Linear(xt.shape[1], self.hidden), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(self.hidden, self.hidden), nn.GELU(), nn.Linear(self.hidden, 1),
        )
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        loss_fn = nn.HuberLoss(delta=0.5)
        n = len(xt)
        g = torch.Generator().manual_seed(self.seed)
        self.net.train()
        for _ in range(self.epochs):
            perm = torch.randperm(n, generator=g)
            for i in range(0, n, 512):
                b = perm[i : i + 512]
                opt.zero_grad()
                loss = loss_fn(self.net(xt[b]), yt[b])
                loss.backward()
                opt.step()
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        import torch

        self.net.eval()
        with torch.no_grad():
            z = self.net(torch.tensor(self.xs.transform(X.to_numpy()), dtype=torch.float32))
        return self.sc.inverse(z.numpy().ravel())


def conformalize(q: pd.DataFrame, y_cal: np.ndarray, q_cal: pd.DataFrame, alpha: float = 0.2):
    """Conformalized quantile regression (Romano et al., 2019) for the [q10, q90] band."""
    scores = np.maximum(q_cal["q10"].to_numpy() - y_cal, y_cal - q_cal["q90"].to_numpy())
    n = len(scores)
    k = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    adj = float(np.quantile(scores, k))
    out = q.copy()
    out["q10"] -= adj
    out["q90"] += adj
    return out
