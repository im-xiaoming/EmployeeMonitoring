"""Turning per-frame votes into a stable state (EMA + hold)."""
from dataclasses import dataclass


@dataclass
class Smoothing:
    # The vote is smoothed with a time-based EMA. A two-state HMM and particle filters were tried instead on
    # worktime and did not do better (see README).
    hold_sec: float = 2.0                  # how long a new state must persist before switching
