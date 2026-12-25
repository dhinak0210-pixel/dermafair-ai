"""Stage 2: MaRS Mahalanobis Residual Autoencoder OOD detector."""

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class MaRSAutoencoder(nn.Module):
    """Symmetric residual autoencoder: in_dim -> 512 -> 128 -> 512 -> in_dim."""

    def __init__(self, in_dim: int = 6144):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Linear(512, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(128, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Linear(512, in_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class MaRSDetector:
    """Fits MaRS autoencoder on id_train and ridge-regularized Mahalanobis covariance on id_val residuals."""

    def __init__(self, in_dim: int = 6144, shrinkage: float = 1e-2):
        self.in_dim = in_dim
        self.shrinkage = shrinkage
        self.ae = MaRSAutoencoder(in_dim=in_dim)
        self.mean_r: np.ndarray | None = None
        self.cov_inv: np.ndarray | None = None

    def fit(self, x_train: np.ndarray, x_val: np.ndarray, epochs: int = 15, batch_size: int = 64) -> None:
        self.ae.train()
        opt = torch.optim.AdamW(self.ae.parameters(), lr=1e-3, weight_decay=1e-4)
        loader = DataLoader(TensorDataset(torch.tensor(x_train, dtype=torch.float32)), batch_size=batch_size, shuffle=True)
        for _ in range(epochs):
            for (bx,) in loader:
                opt.zero_grad()
                recon = self.ae(bx)
                loss = torch.mean((bx - recon) ** 2)
                loss.backward()
                opt.step()

        self.ae.eval()
        with torch.no_grad():
            xv = torch.tensor(x_val, dtype=torch.float32)
            r_val = (xv - self.ae(xv)).numpy().astype(np.float64)

        self.mean_r = np.mean(r_val, axis=0, keepdims=True)
        centered = r_val - self.mean_r
        try:
            from sklearn.covariance import LedoitWolf

            lw = LedoitWolf(assume_centered=True).fit(centered)
            self.cov_inv = np.linalg.pinv(lw.covariance_ + self.shrinkage * np.eye(self.in_dim, dtype=np.float64))
        except Exception:
            cov = np.cov(centered, rowvar=False) + max(self.shrinkage, 0.25) * np.eye(self.in_dim, dtype=np.float64)
            self.cov_inv = np.linalg.pinv(cov)

    def score(self, x: np.ndarray) -> np.ndarray:
        """Compute S_MaRS(x) = r(x)^T Sigma^-1 r(x). Higher = more likely unknown disease."""
        if self.mean_r is None or self.cov_inv is None:
            raise RuntimeError("MaRSDetector must be fitted before scoring.")
        self.ae.eval()
        with torch.no_grad():
            xt = torch.tensor(x, dtype=torch.float32)
            r = (xt - self.ae(xt)).numpy().astype(np.float64)
        centered = r - self.mean_r
        # Vectorized quadratic form diag(centered @ cov_inv @ centered.T)
        left = centered @ self.cov_inv
        return np.sum(left * centered, axis=1)

    def save(self, path: str) -> None:
        torch.save(
            {
                "in_dim": self.in_dim,
                "shrinkage": self.shrinkage,
                "ae_state": self.ae.state_dict(),
                "mean_r": torch.from_numpy(self.mean_r) if self.mean_r is not None else None,
                "cov_inv": torch.from_numpy(self.cov_inv) if self.cov_inv is not None else None,
            },
            path,
        )

    @classmethod
    def load(cls, path: str) -> "MaRSDetector":
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        det = cls(in_dim=ckpt["in_dim"], shrinkage=ckpt["shrinkage"])
        det.ae.load_state_dict(ckpt["ae_state"])
        det.ae.eval()
        det.mean_r = ckpt["mean_r"].numpy() if ckpt["mean_r"] is not None else None
        det.cov_inv = ckpt["cov_inv"].numpy() if ckpt["cov_inv"] is not None else None
        return det
