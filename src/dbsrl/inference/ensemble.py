"""Equal-weight mixture of NPE posteriors (plan remedy for an overconfident NPE: "an ensemble of 5 estimators").

EnsemblePosterior(members, estimators): members are sbi DirectPosteriors (sampling, truncated to the prior box),
estimators their density estimators (log q). Sampling draws an equal share from each member; log_prob is the
mixture density log( mean_k q_k(theta | x) )."""
import math

import torch


class EnsemblePosterior:
    def __init__(self, members, estimators):
        self.members, self.estimators = list(members), list(estimators)
        self.k = len(self.members)

    def sample_batched(self, shape, x, show_progress_bars=False):
        n = int(shape[0])
        per = [n // self.k + (1 if i < n % self.k else 0) for i in range(self.k)]
        return torch.cat([m.sample_batched((p,), x=x, show_progress_bars=show_progress_bars)
                          for m, p in zip(self.members, per) if p > 0], dim=0)

    def sample(self, shape, x, show_progress_bars=False):
        return self.sample_batched(shape, x=x.reshape(1, -1), show_progress_bars=show_progress_bars)[:, 0]

    @torch.no_grad()
    def log_prob_batched(self, theta, x):
        """theta (S, B, d), x (B, ...) -> (S, B) mixture log density."""
        lq = torch.stack([e.log_prob(theta, condition=x) for e in self.estimators])
        return torch.logsumexp(lq, dim=0) - math.log(self.k)
