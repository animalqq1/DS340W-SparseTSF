"""
SparseTSF-R = SparseTSF + a small "recent residual" correction branch  (DS 340W, Andrew Sim)

Why: SparseTSF forecasts each hour of the day only from the same hour on previous days.
That makes it tiny and good at the daily pattern, but it barely reacts when the last few
hours drift away from that pattern (for example a sudden drop in oil temperature).

What this file does:
    forecast = SparseTSF(x)              <- Branch 1: the original model, unchanged
             + correction(recent hours)  <- Branch 2: new

Branch 2, step by step (for every variable separately, like SparseTSF):
    1. typical day : average of the 30 days in the 720-hour window, hour by hour (24 values)
    2. deviation   : last 48 hours minus the typical day   -> how unusual the recent hours are
    3. summary     : 48 deviations -> 2 numbers            (encoder)
    4. correction  : 2 numbers -> one correction per future hour (decoder)
The decoder starts at zero, so before training SparseTSF-R gives exactly the SparseTSF forecast.

Options used for the comparison table (all off by default = the proposed SparseTSF-R):
    --res_hidden 64       R-TiDE      : encoder = TiDE residual block (dense-ReLU-dense + linear skip)
    --res_mode decay      R-Decay     : one deviation score that fades as phi^h over the horizon,
                                        like oil that cools/heats exponentially (first-order thermal model)
    --res_deseason 0      R-NoDeseason: ablation, the branch sees the raw recent hours (no step 1-2)
    --two_stage 1         R-TwoStage  : training option (exp/exp_main.py): train SparseTSF first,
                                        freeze it, then train only Branch 2

Shapes: input x [batch, 720, channels] -> output [batch, H, channels]
Self-test (run from the repo root):  python -m models.SparseTSF_R
"""
import math

import torch
import torch.nn as nn


class TiDEResidualBlock(nn.Module):
    """Residual block from the TiDE paper: Linear -> ReLU -> Linear (-> Dropout) plus a linear skip."""

    def __init__(self, in_dim, hidden_dim, out_dim, dropout=0.0):
        super().__init__()
        self.dense = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.ReLU(),
                                   nn.Linear(hidden_dim, out_dim), nn.Dropout(dropout))
        self.skip = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        return self.dense(x) + self.skip(x)


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.period_len = configs.period_len
        assert self.seq_len % self.period_len == 0, "seq_len must be a multiple of period_len"
        assert self.pred_len % self.period_len == 0, "pred_len must be a multiple of period_len"
        self.seg_num_x = self.seq_len // self.period_len   # 30 days
        self.seg_num_y = self.pred_len // self.period_len

        # ---------------- Branch 1: SparseTSF (same layers as models/SparseTSF.py) ----------------
        self.conv1d = nn.Conv1d(in_channels=1, out_channels=1, kernel_size=1 + 2 * (self.period_len // 2),
                                stride=1, padding=self.period_len // 2, padding_mode="zeros", bias=False)
        self.linear = nn.Linear(self.seg_num_x, self.seg_num_y, bias=False)

        # ---------------- Branch 2: recent-residual correction (new) ----------------
        self.use_residual = int(getattr(configs, "use_residual", 1))
        self.res_len = int(getattr(configs, "res_len", 48))
        self.res_rank = int(getattr(configs, "res_rank", 2))
        self.res_hidden = int(getattr(configs, "res_hidden", 0))
        self.res_dropout = float(getattr(configs, "res_dropout", 0.0))
        self.res_deseason = int(getattr(configs, "res_deseason", 1))
        self.res_mode = str(getattr(configs, "res_mode", "lowrank"))
        assert self.res_mode in ("lowrank", "decay"), "res_mode must be 'lowrank' or 'decay'"
        assert 0 < self.res_len <= self.seq_len, "res_len must be between 1 and seq_len"

        if self.use_residual and self.res_mode == "decay":
            # correction for future hour h (h = 1..H):  (e . deviations) * phi^h,  phi = sigmoid(theta)
            self.res_e = nn.Parameter(torch.zeros(self.res_len))             # starts at 0 -> exactly SparseTSF
            self.res_theta = nn.Parameter(torch.tensor(math.log(0.95 / 0.05)))  # phi starts at 0.95
            self.register_buffer("res_steps", torch.arange(1, self.pred_len + 1, dtype=torch.float32))
        elif self.use_residual:
            if self.res_hidden > 0:
                self.res_enc = TiDEResidualBlock(self.res_len, self.res_hidden, self.res_rank, self.res_dropout)
            else:
                self.res_enc = nn.Linear(self.res_len, self.res_rank, bias=False)
            self.res_dec = nn.Linear(self.res_rank, self.pred_len, bias=False)
            nn.init.zeros_(self.res_dec.weight)                                  # starts exactly at SparseTSF

        n_params = sum(p.numel() for p in self.parameters())
        print(f"[SparseTSF_R] parameters: {n_params} (use_residual={self.use_residual}, res_mode={self.res_mode}, "
              f"res_len={self.res_len}, res_rank={self.res_rank}, res_hidden={self.res_hidden}, "
              f"res_deseason={self.res_deseason})")

    def forward(self, x):
        batch_size = x.shape[0]
        # normalisation as in SparseTSF: subtract the window mean;  b,s,c -> b,c,s
        seq_mean = torch.mean(x, dim=1).unsqueeze(1)
        xc = (x - seq_mean).permute(0, 2, 1)                                     # B, C, L

        # ---------------- Branch 1: SparseTSF ----------------
        z = self.conv1d(xc.reshape(-1, 1, self.seq_len)).reshape(-1, self.enc_in, self.seq_len) + xc
        z = z.reshape(-1, self.seg_num_x, self.period_len).permute(0, 2, 1)       # B*C, 24, 30
        y = self.linear(z)                                                        # B*C, 24, H/24
        y = y.permute(0, 2, 1).reshape(batch_size, self.enc_in, self.pred_len)    # B, C, H

        # ---------------- Branch 2: recent residual ----------------
        if self.use_residual:
            if self.res_deseason:
                # step 1: typical day = mean over the 30 days for each hour of the day
                typical_day = xc.reshape(batch_size, self.enc_in, self.seg_num_x, self.period_len).mean(dim=2)
                # step 2: subtract it from every day of the window
                deviation = xc - typical_day.repeat(1, 1, self.seg_num_x)         # B, C, L
            else:
                deviation = xc
            recent = deviation[:, :, -self.res_len:]                              # B, C, 48
            if self.res_mode == "decay":
                score = (recent * self.res_e).sum(dim=-1, keepdim=True)           # B, C, 1
                correction = score * torch.sigmoid(self.res_theta) ** self.res_steps   # B, C, H
            else:
                correction = self.res_dec(self.res_enc(recent))                  # steps 3-4: B, C, H
            y = y + correction

        # back to b,s,c and add the mean back
        return y.permute(0, 2, 1) + seq_mean


if __name__ == "__main__":
    from types import SimpleNamespace
    from models import SparseTSF

    torch.manual_seed(0)
    variants = [("SparseTSF-R", dict()), ("R-TiDE", dict(res_hidden=64)), ("R-Decay", dict(res_mode="decay")),
                ("R-NoDeseason", dict(res_deseason=0))]
    for name, extra in variants:
        cfg = SimpleNamespace(seq_len=720, pred_len=96, enc_in=7, period_len=24, use_residual=1, res_len=48,
                              res_rank=2, res_hidden=0, res_dropout=0.0, res_mode="lowrank", res_deseason=1)
        for k, v in extra.items():
            setattr(cfg, k, v)
        m = Model(cfg).eval()
        x = torch.randn(4, 720, 7)
        y = m(x)
        assert y.shape == (4, 96, 7), y.shape
        # before training, SparseTSF-R must give exactly the SparseTSF forecast (same Branch-1 weights)
        base = SparseTSF.Model(cfg).eval()
        base.conv1d.load_state_dict(m.conv1d.state_dict())
        base.linear.load_state_dict(m.linear.state_dict())
        diff = (base(x) - y).abs().max().item()
        assert diff < 1e-5, diff
        # after two training steps every parameter has received a gradient
        m.train()
        opt = torch.optim.Adam(m.parameters(), lr=1e-2)
        for _ in range(2):
            opt.zero_grad()
            loss = ((m(x) - x[:, -96:, :]) ** 2).mean()
            loss.backward()
            opt.step()
        dead = [n for n, p in m.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
        assert not dead, dead
        print(f"self-test passed: {name:<13} output {tuple(y.shape)}, difference to SparseTSF at start = {diff:.1e}")
