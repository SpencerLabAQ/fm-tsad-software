import pandas as pd
import numpy as np
import torch
import torch.nn as nn

from merlion.models.anomaly.base import DetectorBase, DetectorConfig
from merlion.utils import TimeSeries
from merlion.post_process.threshold import Threshold
from merlion.evaluate.anomaly import TSADMetric

from torch.utils.data import Dataset, DataLoader
import logging

class WindowDataset(Dataset):
    """
    Turns one long series into many fixed-length windows.
    Returns (window, target_window) where target_window has anomalies imputed (optional).
    """
    def __init__(self, x: np.ndarray, y: np.ndarray | None, window: int, stride: int):
        self.x = x.astype(np.float64)
        self.y = None if y is None else y.astype(np.int64)
        self.window = window
        self.stride = stride
        self.starts = list(range(0, max(1, len(x) - window + 1), stride))

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, i: int):
        s = self.starts[i]
        w = self.x[s : s + self.window]
        if len(w) < self.window:  # pad last window if needed
            w = np.pad(w, (0, self.window - len(w)))

        target = w.copy()
        if self.y is not None:
            lab = self.y[s : s + self.window]
            if len(lab) < self.window:
                lab = np.pad(lab, (0, self.window - len(lab)))
            # impute anomalies with window median like your train_one_epoch does
            med = np.median(target)
            target[lab.astype(bool)] = med

        return torch.from_numpy(w), torch.from_numpy(target)


class VAEDetectorConfig(DetectorConfig):
    # keep Merlion's label generation available; you can swap this out for quantile later
    _default_threshold = Threshold(alm_threshold=0.0)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        # --- Architecture (Table 13) ---
        self.window = 512          # input subsequence length
        self.hidden_layers = 1     # number of hidden layers
        self.hidden_size = 128     # hidden layer width
        self.latent_dim = 92       # latent layer size (mu/sigma each over 92 dims)

        # --- Training (Table 9) ---
        self.lr = 0.002847
        self.betas = (0.41993, 0.57462)   # Adam betas
        self.epochs = 42
        self.batch_buildings = 160        # matches paper "Batch Size 160"
        self.seed = 42

        # Runtime (paper doesn’t prescribe; keep sensible defaults)
        self.device = None  # auto: cuda if available else cpu

class VAEDetector(DetectorBase):
    config_class = VAEDetectorConfig
    _default_post_rule_train_config = dict(metric=TSADMetric.F1)

    @property
    def require_even_sampling(self) -> bool:
        return False

    @property
    def require_univariate(self) -> bool:
        return True

    def __init__(self, config: VAEDetectorConfig):
        super().__init__(config)
        self._device = torch.device(config.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = VarEncoderDecoder(
            hidden_layers=config.hidden_layers,
            hidden_size=config.hidden_size,
            latent_dim=config.latent_dim,
            seq_length=config.window,
        ).to(self._device).double()

    def _train(self, train_data: pd.DataFrame, train_config=None) -> pd.DataFrame:
        labels_pd = None
        if train_config is not None and hasattr(train_config, "anomaly_labels") and train_config.anomaly_labels is not None:
            labels_pd = train_config.anomaly_labels

        x = train_data.iloc[:, 0].astype(float).to_numpy()
        y = None if labels_pd is None else labels_pd.iloc[:, 0].fillna(0).astype(int).to_numpy()

        window = self.config.window
        stride = window 

        ds = WindowDataset(x=x, y=y, window=window, stride=stride)
        loader = DataLoader(ds, batch_size=self.config.batch_buildings, shuffle=True, drop_last=True)

        loss_func = nn.MSELoss()
        opt = torch.optim.Adam(self.model.parameters(), lr=self.config.lr, betas=self.config.betas)

        self.model.train()
        for epoch in range(self.config.epochs):
            losses = []
            for batch_x, batch_target in loader:
                batch_x = batch_x.to(self._device).double()          # [B, 512]
                batch_target = batch_target.to(self._device).double()# [B, 512]

                out = self.model(batch_x)
                loss = loss_func(out, batch_target)

                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_value_(self.model.parameters(), clip_value=5.0)
                opt.step()

                losses.append(loss.detach().cpu().item())

            # optional: log like your loop
            if losses:
                logging.info("epoch=%d train_loss=%.6f", epoch, float(np.mean(losses)))

        return self._get_anomaly_score(train_data)

    def _get_anomaly_score(
        self,
        time_series: pd.DataFrame,
        time_series_prev: pd.DataFrame = None,
    ) -> pd.DataFrame:
        self.model.eval()

        x = time_series.iloc[:, 0].astype(float).to_numpy()
        idx = time_series.index
        W = self.config.window

        scores = np.zeros(len(x), dtype=np.float64)

        with torch.no_grad():
            for start in range(0, len(x), W):
                chunk = x[start : start + W]
                L = len(chunk)

                # pad last window if needed
                if L < W:
                    chunk = np.pad(chunk, (0, W - L))

                t = torch.from_numpy(chunk).to(self._device).double().unsqueeze(0)  # [1, 512]
                recon = self.model(t).squeeze(0).cpu().numpy()[:L]

                scores[start : start + L] = (x[start : start + L] - recon) ** 2

        return pd.DataFrame({"anom_score": scores}, index=idx)



class VarEncoderDecoder(nn.Module):
    def __init__(self,hidden_layers,hidden_size,latent_dim=32,seq_length=512):
        super().__init__()
        
        hidden_sizes=[]
        hidden_sizes.append(seq_length)
        for i in range(hidden_layers):
            hidden_sizes.append(hidden_size)
            hidden_size//=2
        
        self.encoder=nn.ModuleList()
        for i in range(1,len(hidden_sizes)):
            linear=nn.Linear(hidden_sizes[i-1],hidden_sizes[i])
            activation=nn.ReLU()
            norm=nn.BatchNorm1d(hidden_sizes[i])
            self.encoder.append(linear)
            self.encoder.append(norm)
            self.encoder.append(activation)

        self.encoder=nn.Sequential(*self.encoder)
        self.enc_fc_mu=nn.Linear(hidden_sizes[-1],latent_dim)
        self.enc_fc_var=nn.Linear(hidden_sizes[-1],latent_dim)

        self.decoder_in=nn.Linear(latent_dim,hidden_sizes[-1])
        self.decoder=nn.ModuleList()
        hidden_sizes=list(reversed(hidden_sizes))
        for i in range(1,len(hidden_sizes)):
            linear=nn.Linear(hidden_sizes[i-1],hidden_sizes[i])
            activation=nn.LeakyReLU()
            norm=nn.BatchNorm1d(hidden_sizes[i])
            self.decoder.append(linear)
            self.decoder.append(norm)
            self.decoder.append(activation)        
        self.decoder=nn.Sequential(*self.decoder)
        
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        return z

    def forward(self,X):
        X=self.encoder(X)
        mu=self.enc_fc_mu(X)
        log_var=self.enc_fc_var(X)
        X=self.reparameterize(mu,log_var)
        X=self.decoder_in(X)
        X=self.decoder(X)
        return X