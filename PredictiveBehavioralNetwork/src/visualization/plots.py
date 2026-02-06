from __future__ import annotations

from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.optimize import curve_fit  # Use curve_fit for logistic regression
from scipy.special import expit  # Logistic function

from ..data.ibl_loader import SessionBehavior


def set_plotting_style(style: str = "notebook") -> None:
    """Configure matplotlib style."""
    if style == "paper":
        sns.set_context("paper", font_scale=1.5)
        sns.set_style("ticks")
    else:
        sns.set_context("notebook", font_scale=1.2)
        sns.set_style("darkgrid")


def _psychometric_function(x, bias, threshold, lapse_low, lapse_high):
    """4-parameter logistic function."""
    return lapse_low + (1 - lapse_low - lapse_high) * expit((x - bias) / threshold)


def plot_psychometric_curve(
    session: SessionBehavior,
    ax: Optional[plt.Axes] = None,
    fit_curve: bool = True,
    color: str = "black",
) -> plt.Axes:
    """Plot the psychometric curve (choice right probability vs signed contrast)."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 4))

    df = session.trials
    
    # Calculate prob right per contrast level
    summary = df.groupby("signed_contrast")["choice"].agg(
        prob_right=lambda x: (x == 1).mean(),
        n=lambda x: len(x),
        sem=lambda x: np.sqrt(((x == 1).mean() * (1 - (x == 1).mean())) / len(x))
    ).reset_index()

    # Plot data points
    ax.errorbar(
        summary["signed_contrast"],
        summary["prob_right"],
        yerr=summary["sem"],
        fmt="o",
        color=color,
        label="Data"
    )

    if fit_curve and len(summary) > 4:
        try:
            popt, _ = curve_fit(
                _psychometric_function,
                summary["signed_contrast"],
                summary["prob_right"],
                p0=[0, 0.2, 0.05, 0.05],
                bounds=([-0.5, 0.01, 0, 0], [0.5, 1, 0.5, 0.5])
            )
            x_fit = np.linspace(df.signed_contrast.min(), df.signed_contrast.max(), 100)
            y_fit = _psychometric_function(x_fit, *popt)
            ax.plot(x_fit, y_fit, color=color, alpha=0.7, label="Fit")
        except Exception:
            pass  # Fit failed, just show points

    ax.set_xlabel("Signed Contrast")
    ax.set_ylabel("Probability Choosing Right")
    ax.set_ylim(-0.05, 1.05)
    ax.axhline(0.5, linestyle="--", color="gray", alpha=0.5)
    ax.axvline(0, linestyle="--", color="gray", alpha=0.5)
    
    return ax


def plot_session_summary(session: SessionBehavior, figsize: Tuple[int, int] = (12, 10)) -> plt.Figure:
    """Create a 2x2 summary plot of the session."""
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    df = session.trials

    # 1. Psychometric Curve
    plot_psychometric_curve(session, ax=axes[0, 0])
    axes[0, 0].set_title("Psychometric Curve")

    # 2. Performance over time (rolling avg)
    rolling_perf = df["correct"].rolling(window=50).mean()
    axes[0, 1].plot(rolling_perf, color="green")
    axes[0, 1].set_xlabel("Trial Number")
    axes[0, 1].set_ylabel("Performance (50-trial rolling avg)")
    axes[0, 1].set_title("Performance over Session")
    axes[0, 1].set_ylim(0, 1)
    axes[0, 1].axhline(0.5, linestyle="--", color="gray")

    # 3. Reaction Time Histogram
    sns.histplot(df["reaction_time"], bins=30, ax=axes[1, 0], kde=True)
    axes[1, 0].set_xlabel("Reaction Time (s)")
    axes[1, 0].set_title("Reaction Time Distribution")
    axes[1, 0].set_xlim(0, 2)  # Focus on fast responses

    # 4. Choice Sequence (First 100 trials)
    limit = min(100, len(df))
    subset = df.iloc[:limit]
    axes[1, 1].scatter(range(limit), subset["choice"], c=subset["correct"], cmap="coolwarm", s=20)
    axes[1, 1].set_yticks([-1, 1])
    axes[1, 1].set_yticklabels(["Left", "Right"])
    axes[1, 1].set_xlabel("Trial Number")
    axes[1, 1].set_title(f"First {limit} Choices (Red=Wrong, Blue=Correct)")

    plt.tight_layout()
    return fig
