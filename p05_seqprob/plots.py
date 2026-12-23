"""Every figure in the report and the deck, drawn from saved results.

What it is: one function per figure, in P1's plot style.
Why it exists in a voice agent: the trade between answering and asking again is
easier to argue about as a picture.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from p01_phoneline.plots import SERIES_COLORS, new_figure, save_figure
from p05_seqprob import OUTPUT_DIR, store
from p05_seqprob.capstone.bench import SYSTEMS

BLUE, ORANGE, GREEN, PURPLE = SERIES_COLORS
SNRS = (20, 10, 5)


def _save(fig, name: str) -> Path:
    return save_figure(fig, name, OUTPUT_DIR / f"{name}.png")


def exact_match() -> Path:
    table = [r for r in store.load("bench")["table"] if r["set"] == "cases"]
    fig, axes = new_figure(1, 1, 3.0)
    ax = axes[0, 0]
    for i, (system, color) in enumerate(zip(SYSTEMS, (ORANGE, BLUE, GREEN))):
        rows = [next(r for r in table if r["system"] == system and r["snr_db"] == snr) for snr in SNRS]
        values = np.array([100 * r["exact"] for r in rows])
        low, high = (np.array([100 * r["exact_95"][k] for r in rows]) for k in (0, 1))
        x = np.arange(3) + (i - 1) * 0.27
        ax.bar(x, values, 0.25, color=color, label=system)
        ax.errorbar(x, values, [values - low, high - values], fmt="none", ecolor="#555555", elinewidth=1, capsize=3)
    ax.set_xticks(range(3), [f"{s} dB" for s in SNRS])
    ax.set_ylabel("all nine digits right, %")
    ax.set_title("The number's structure does most of the work", loc="left")
    ax.legend(frameon=False)
    return _save(fig, "exact_match")


def lm_weight() -> Path:
    sweeps = store.load("bench")["lm_sweep"]
    fig, axes = new_figure(1, 3, 2.6, sharey=True)
    for ax, kind in zip(axes.flat, ("cases", "templates", "uniform")):
        for snr, color in zip(SNRS, (BLUE, GREEN, ORANGE)):
            rows = sweeps[f"{kind}_{snr}"]
            ax.plot([r["lm_weight"] for r in rows], [100 * r["der"] for r in rows], marker="o", ms=3, color=color, label=f"{snr} dB")
        ax.set_title(kind, loc="left")
        ax.set_xlabel("language model weight")
    axes[0, 0].set_ylabel("digit errors, %")
    axes[0, 0].legend(frameon=False)
    return _save(fig, "lm_weight")


def ask_again() -> Path:
    rows = store.load("bench")["margin_sweep"]
    fig, axes = new_figure(1, 1, 2.8)
    ax, x = axes[0, 0], [r["margin"] for r in rows]
    for key, color in (("right record", GREEN), ("asked again", BLUE), ("wrong record", ORANGE)):
        ax.plot(x, [100 * r[key] for r in rows], marker="o", ms=4, color=color, label=key)
    ax.axvline(store.load("settings")["decoder"]["margin"], color="#888888", lw=1, ls="--")
    ax.set_xlabel("how far ahead the best number must be")
    ax.set_ylabel("calls, %")
    ax.legend(frameon=False)
    return _save(fig, "ask_again")


def all_figures() -> list[Path]:
    return [exact_match(), lm_weight(), ask_again()]
