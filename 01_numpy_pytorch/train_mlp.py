"""Week 1 gate: fit a small MLP to noisy sin(x) with a train/val split.

Run from anywhere:  python 01_numpy_pytorch/train_mlp.py
Result (seed 0): train MSE ~0.0093, val MSE ~0.0099 (noise floor = 0.1^2 = 0.01).
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")


# ----- plotting (boilerplate) -----
def save_plots(hist, x, y, xs, ys_pred, out=OUT_DIR):
    os.makedirs(out, exist_ok=True)
    ep, tr, va = zip(*hist)
    plt.figure(); plt.semilogy(ep, tr, label="train"); plt.semilogy(ep, va, label="val")
    plt.xlabel("epoch"); plt.ylabel("MSE"); plt.legend(); plt.savefig(f"{out}/loss.png"); plt.close()
    plt.figure(); plt.scatter(x, y, s=4, alpha=0.3, label="data")
    plt.plot(xs, np.sin(xs), "k--", label="sin"); plt.plot(xs, ys_pred, "r", label="MLP")
    plt.legend(); plt.savefig(f"{out}/fit.png"); plt.close()


# ----- data -----
torch.manual_seed(0)
x = torch.rand(1000, 1) * 4 * torch.pi - 2 * torch.pi   # uniform in [-2pi, 2pi), shape (1000, 1)
y = torch.sin(x) + torch.randn(1000, 1) * 0.1           # noise std 0.1

idx = torch.randperm(1000)                              # one shuffle, shared by x and y
train_idx, val_idx = idx[:800], idx[800:]
x_train, y_train = x[train_idx], y[train_idx]
x_val, y_val = x[val_idx], y[val_idx]


# ----- model -----
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(1, 64)
        self.l2 = nn.Linear(64, 64)
        self.l3 = nn.Linear(64, 1)
        self.act = nn.Tanh()

    def forward(self, x):
        x = self.act(self.l1(x))
        x = self.act(self.l2(x))
        return self.l3(x)                               # no activation: output is a plain number


model = MLP()

# ----- training loop -----
loss_fn = nn.MSELoss()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
hist = []

for epoch in range(2000):
    pred = model(x_train)
    loss = loss_fn(pred, y_train)
    opt.zero_grad()
    loss.backward()
    opt.step()

    if epoch % 100 == 0:
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(x_val), y_val)
        model.train()
        print(epoch, loss.item(), val_loss.item())
        hist.append((epoch, loss.item(), val_loss.item()))

# "perfect model" check: true sin(x) on val data should also score ~0.01
print("noise floor (true sin on val):", loss_fn(torch.sin(x_val), y_val).item())

# ----- plots -----
xs = torch.linspace(-2 * torch.pi, 2 * torch.pi, 500).unsqueeze(1)
model.eval()
with torch.no_grad():
    ys_pred = model(xs)

save_plots(hist, x.numpy().ravel(), y.numpy().ravel(), xs.numpy().ravel(), ys_pred.numpy().ravel())
