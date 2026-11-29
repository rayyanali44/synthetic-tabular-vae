import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

LOG2PI = float(np.log(2 * np.pi))
LOG_SIGMA_LOW, LOG_SIGMA_HIGH = float(np.log(0.1)), 0.0

class VAE(nn.Module):
    """VAE for tabular data. n_classes=0 -> plain VAE, n_classes>0 -> CVAE."""

    def __init__(self, input_dim=30, latent_dim=8, hidden=128, n_classes=0):
        super().__init__()
        self.input_dim, self.latent_dim, self.n_classes = input_dim, latent_dim, n_classes
        self.enc = nn.Sequential(
            nn.Linear(input_dim + n_classes, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.mu = nn.Linear(hidden, latent_dim)
        self.logvar = nn.Linear(hidden, latent_dim)
        self.dec = nn.Sequential(
            nn.Linear(latent_dim + n_classes, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, input_dim),
        )
        # raw parameter; sigma = exp(LOW + (HIGH-LOW)*sigmoid(raw)), starts at sigma ~0.6
        self.log_sigma = nn.Parameter(torch.full((input_dim,), 1.28))

    def _sigma_log(self):
        return LOG_SIGMA_LOW + (LOG_SIGMA_HIGH - LOG_SIGMA_LOW) * torch.sigmoid(self.log_sigma)

    def _onehot(self, y):
        return F.one_hot(y.long(), self.n_classes).float()

    def forward(self, x, y=None):
        h_in = x
        if self.n_classes:
            yo = self._onehot(y)
            h_in = torch.cat([x, yo], dim=1)
        h = self.enc(h_in)
        mu, logvar = self.mu(h), self.logvar(h)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        d_in = torch.cat([z, yo], dim=1) if self.n_classes else z
        return self.dec(d_in), mu, logvar

    @torch.no_grad()
    def sample(self, n, y=None, noise=True):
        """Sample from the prior. noise=True adds the learned decoder noise (TVAE-style)."""
        self.eval()
        dev = next(self.parameters()).device
        z = torch.randn(n, self.latent_dim, device=dev)
        if self.n_classes:
            y = torch.as_tensor(y, device=dev)
            z = torch.cat([z, self._onehot(y)], dim=1)
        x = self.dec(z)
        if noise:
            x = x + torch.randn_like(x) * torch.exp(self._sigma_log())
        return x.cpu().numpy()


def vae_loss(model, x, x_hat, mu, logvar, beta=1.0):
    """Gaussian NLL with learned sigma (summed over features) + beta * KL. Batch means."""
    log_s = model._sigma_log()
    recon = 0.5 * (((x - x_hat) / torch.exp(log_s)) ** 2 + 2 * log_s + LOG2PI).sum(1).mean()
    kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(1)).mean()
    return recon + beta * kl, recon, kl


def train_vae(model, Xtr, Xval, ytr=None, yval=None, epochs=300, batch_size=64,
              lr=1e-3, beta=1.0, warmup=50, seed=0, verbose=True):
    """Trains with KL annealing. Returns (history DataFrame, best model state)."""
    torch.manual_seed(seed)
    dev = next(model.parameters()).device
    Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
    Xval_t = torch.tensor(Xval, dtype=torch.float32, device=dev)
    ytr_t = None if ytr is None else torch.as_tensor(ytr).long()
    yval_t = None if yval is None else torch.as_tensor(yval, device=dev).long()

    tensors = [Xtr_t] if ytr_t is None else [Xtr_t, ytr_t]
    loader = DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    hist, best_val, best_state = [], float("inf"), None
    for ep in range(1, epochs + 1):
        b = beta * min(1.0, ep / warmup) if warmup else beta
        model.train()
        tr_tot = tr_rec = tr_kl = 0.0
        for batch in loader:
            x = batch[0].to(dev)
            y = batch[1].to(dev) if len(batch) > 1 else None
            x_hat, mu, logvar = model(x, y)
            loss, rec, kl = vae_loss(model, x, x_hat, mu, logvar, b)
            opt.zero_grad(); loss.backward(); opt.step()
            n = len(x)
            tr_tot += loss.item() * n; tr_rec += rec.item() * n; tr_kl += kl.item() * n
        N = len(Xtr_t)

        model.eval()
        with torch.no_grad():
            x_hat, mu, logvar = model(Xval_t, yval_t)
            v_loss, v_rec, v_kl = vae_loss(model, Xval_t, x_hat, mu, logvar, beta)
        hist.append(dict(epoch=ep, beta=b, train_loss=tr_tot / N, train_recon=tr_rec / N,
                         train_kl=tr_kl / N, val_loss=v_loss.item(),
                         val_recon=v_rec.item(), val_kl=v_kl.item()))
        # only keep best checkpoint once annealing is finished (loss is comparable)
        if ep >= warmup and v_loss.item() < best_val:
            best_val = v_loss.item()
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if verbose and ep % 50 == 0:
            print(f"ep {ep:4d} | train {tr_tot/N:8.3f} | val {v_loss.item():8.3f} "
                  f"| recon {v_rec.item():8.3f} | kl {v_kl.item():7.3f}")
    return pd.DataFrame(hist), best_state