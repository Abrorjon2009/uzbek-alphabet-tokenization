"""Figures for the results."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

COLORS = {"old": "#c0392b", "old_apostrophe": "#7d3c98", "og_only": "#e08e0b", "new": "#2471a3"}
LABELS = {"old": "old, correct ʻ (U+02BB)", "old_apostrophe": "old, typed with '",
          "og_only": "only Oʻ/Gʻ → Ö/Ğ", "new": "full reform"}


def plot_fertility(df: pd.DataFrame, family: str, split: str, out: Path) -> None:
    d = df[(df.family == family) & (df.split == split)]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for cond in ["old", "old_apostrophe", "og_only", "new"]:
        s = d[d.condition == cond].sort_values("vocab_size")
        if len(s):
            ax.plot(s.vocab_size, s.fertility, "o-", color=COLORS[cond], label=LABELS[cond])
    ax.set_xscale("log", base=2)
    ax.set_xlabel("vocabulary size")
    ax.set_ylabel("fertility (tokens per word)")
    ax.set_title(f"{family} tokenizer, {split} text")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_savings(df: pd.DataFrame, out: Path) -> None:
    """Percent fewer tokens (new vs old) for every family and split."""
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for (family, split), d in df.groupby(["family", "split"]):
        piv = d.pivot_table(index="vocab_size", columns="condition", values="tokens")
        if {"old", "new"} <= set(piv.columns):
            saving = 100 * (1 - piv["new"] / piv["old"])
            ax.plot(saving.index, saving.values, "o-", label=f"{family} · {split}")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("vocabulary size")
    ax.set_ylabel("% fewer tokens (new vs old)")
    ax.set_title("Token savings from the 2026 alphabet")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_real(df: pd.DataFrame, out: Path) -> None:
    if df.empty:
        print("no production tokenizers loaded: skipping real_tokenizers.png")
        return
    piv = df.pivot_table(index="tokenizer", columns="spelling", values="vs_correct_pct")
    order = [c for c in ["apostrophe", "left_quote", "backtick", "new_alphabet"] if c in piv.columns]
    ax = piv[order].plot.bar(figsize=(7.5, 4.2), rot=0)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_ylabel("% tokens vs correct ʻ (U+02BB)")
    ax.set_xlabel("")
    ax.set_title("Same Uzbek text, different spellings of Oʻ/Gʻ")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out, dpi=160)
    plt.close()
