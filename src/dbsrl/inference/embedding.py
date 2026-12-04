"""1D-CNN embedding of the 100-bin log10 spectrum (1-100 Hz) for NPE model B (step 3.4).
Kept in the package so a saved posterior can be loaded anywhere (pickle needs the class importable)."""
import torch


class SpectrumCNN(torch.nn.Module):
    def __init__(self, n_bins: int = 100, out: int = 16):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Conv1d(1, 16, 5, padding=2), torch.nn.ReLU(), torch.nn.MaxPool1d(2),
            torch.nn.Conv1d(16, 32, 5, padding=2), torch.nn.ReLU(), torch.nn.MaxPool1d(2), torch.nn.Flatten(),
            torch.nn.Linear(32 * (n_bins // 4), 64), torch.nn.ReLU(), torch.nn.Linear(64, out))

    def forward(self, x):
        return self.net(x.unsqueeze(1))
