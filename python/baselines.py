"""Classical unsupervised anomaly-detection baselines (C1)."""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


class PCAReconstructionBaseline:
    """PCA reconstruction-error anomaly scorer fitted on background only."""

    def __init__(self, n_components: int, feature_slice: slice | None = None) -> None:
        self.n_components = n_components
        self.feature_slice = feature_slice
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=n_components)

    def _select(self, x: np.ndarray) -> np.ndarray:
        return x[:, self.feature_slice] if self.feature_slice is not None else x

    def fit(self, x_bg: np.ndarray) -> PCAReconstructionBaseline:
        xs = self.scaler.fit_transform(self._select(x_bg))
        self.pca.fit(xs)
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        xs = self.scaler.transform(self._select(x))
        recon = self.pca.inverse_transform(self.pca.transform(xs))
        return np.mean((xs - recon) ** 2, axis=1).astype(np.float64)


class IsolationForestBaseline:
    """Isolation Forest anomaly scorer fitted on background only."""

    def __init__(self, n_estimators: int = 200, random_state: int = 42) -> None:
        self.scaler = StandardScaler()
        self.model = IsolationForest(n_estimators=n_estimators, random_state=random_state)

    def fit(self, x_bg: np.ndarray) -> IsolationForestBaseline:
        xs = self.scaler.fit_transform(x_bg)
        self.model.fit(xs)
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        xs = self.scaler.transform(x)
        return (-self.model.decision_function(xs)).astype(np.float64)


class MahalanobisBaseline:
    """Mahalanobis distance anomaly scorer fitted on background only."""

    def __init__(self, feature_slice: slice | None = None) -> None:
        self.feature_slice = feature_slice
        self.scaler = StandardScaler()
        self.mean_: np.ndarray | None = None
        self.inv_cov_: np.ndarray | None = None

    def _select(self, x: np.ndarray) -> np.ndarray:
        return x[:, self.feature_slice] if self.feature_slice is not None else x

    def fit(self, x_bg: np.ndarray) -> MahalanobisBaseline:
        xs = self.scaler.fit_transform(self._select(x_bg))
        self.mean_ = np.mean(xs, axis=0)
        cov = np.cov(xs, rowvar=False)
        self.inv_cov_ = np.linalg.pinv(cov)
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.inv_cov_ is None:
            raise RuntimeError("Baseline must be fitted before scoring")
        xs = self.scaler.transform(self._select(x))
        diff = xs - self.mean_
        return np.einsum("ij,jk,ik->i", diff, self.inv_cov_, diff).astype(np.float64)
