"""TD3 (Fujimoto et al. 2018), written in PyTorch as pre-registered (Sec. 6): twin critics, target policy smoothing,
delayed actor updates, soft target updates. Actions live in [0, 1] (fraction of A_max): the actor's tanh output u in
[-1, 1] maps to a = (u + 1) / 2; all noise is added in u-space. Time-limit truncation bootstraps (not terminal);
only a failed simulation is a terminal transition.
Defaults follow the original paper (gamma 0.99, tau 0.005, policy noise 0.2, noise clip 0.5, policy delay 2,
lr 3e-4, batch 256, exploration noise 0.1); Phase 6 step 6.1 tunes them on the mean-field environment only."""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn


def mlp(i, o, hidden, out_act=None):
    layers, d = [], i
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU()]; d = h
    layers.append(nn.Linear(d, o))
    if out_act is not None:
        layers.append(out_act)
    return nn.Sequential(*layers)


class ReplayBuffer:
    def __init__(self, obs_dim, size, device):
        self.o = np.zeros((size, obs_dim), np.float32); self.o2 = np.zeros_like(self.o)
        self.u = np.zeros((size, 1), np.float32); self.r = np.zeros((size, 1), np.float32); self.d = np.zeros((size, 1), np.float32)
        self.n, self.i, self.size, self.dev = 0, 0, size, device

    def add_batch(self, o, u, r, o2, d):
        for k in range(len(o)):
            j = self.i; self.o[j], self.u[j], self.r[j], self.o2[j], self.d[j] = o[k], u[k], r[k], o2[k], d[k]
            self.i = (self.i + 1) % self.size; self.n = min(self.n + 1, self.size)

    def sample(self, B, rng):
        idx = rng.integers(0, self.n, B)
        t = lambda x: torch.as_tensor(x[idx], device=self.dev)
        return t(self.o), t(self.u), t(self.r), t(self.o2), t(self.d)


class TD3:
    def __init__(self, obs_dim, hidden=(256, 256), lr=3e-4, gamma=0.99, tau=0.005, policy_noise=0.2, noise_clip=0.5,
                 policy_delay=2, device="cpu", seed=0):
        torch.manual_seed(seed)
        self.actor = mlp(obs_dim, 1, hidden, nn.Tanh()).to(device)
        self.q1, self.q2 = mlp(obs_dim + 1, 1, hidden).to(device), mlp(obs_dim + 1, 1, hidden).to(device)
        self.actor_t, self.q1_t, self.q2_t = copy.deepcopy(self.actor), copy.deepcopy(self.q1), copy.deepcopy(self.q2)
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.opt_q = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=lr)
        self.gamma, self.tau, self.pn, self.nc, self.delay, self.dev = gamma, tau, policy_noise, noise_clip, policy_delay, device
        self.it = 0

    @torch.no_grad()
    def act_u(self, obs):
        return self.actor(torch.as_tensor(obs, dtype=torch.float32, device=self.dev)).cpu().numpy()[:, 0]

    @staticmethod
    def to_action(u):
        return (np.clip(u, -1, 1) + 1.0) / 2.0

    def update(self, buf, B, rng):
        o, u, r, o2, d = buf.sample(B, rng)
        with torch.no_grad():
            nz = (torch.randn_like(u) * self.pn).clamp(-self.nc, self.nc)
            u2 = (self.actor_t(o2) + nz).clamp(-1, 1)
            x2 = torch.cat([o2, u2], 1)
            y = r + self.gamma * (1 - d) * torch.min(self.q1_t(x2), self.q2_t(x2))
        x = torch.cat([o, u], 1)
        lq = ((self.q1(x) - y) ** 2).mean() + ((self.q2(x) - y) ** 2).mean()
        self.opt_q.zero_grad(); lq.backward(); self.opt_q.step()
        self.it += 1; la = None
        if self.it % self.delay == 0:
            la = -self.q1(torch.cat([o, self.actor(o)], 1)).mean()
            self.opt_a.zero_grad(); la.backward(); self.opt_a.step()
            with torch.no_grad():
                for net, tgt in ((self.actor, self.actor_t), (self.q1, self.q1_t), (self.q2, self.q2_t)):
                    for p, pt in zip(net.parameters(), tgt.parameters()):
                        pt.mul_(1 - self.tau).add_(self.tau * p)
        return float(lq), (None if la is None else float(la))

    def state_dict(self):
        return {k: getattr(self, k).state_dict() for k in ("actor", "q1", "q2", "actor_t", "q1_t", "q2_t")}
