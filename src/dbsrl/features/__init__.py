"""Locked feature pipeline (Phase 3). The six pre-registered features plus the log spectrum (CNN input)
and the band-power-only variant. See pipeline.py for the definitions fixed in step 3.1."""
from .pipeline import (BP_FEATURES, FEATURES, WINDOW_S, band_power_features, features, features_window,  # noqa: F401
                       log_spectrum, log_spectrum_window)
