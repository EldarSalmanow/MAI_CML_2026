"""The three visual checks required by the lab."""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .config import EDA_COLUMNS, EDA_PAIRS, TARGET


def plot_eda(df: pd.DataFrame) -> None:
    """Plot the target distribution, feature relationships and correlations."""
    _, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    target, risk, income, correlation = axes.flat
    sns.histplot(data=df, x=TARGET, bins=46, color="#26827d", ax=target)
    target.set(title="Распределение RiskScore", ylabel="Число заявок")

    for ax, (x, y) in zip((risk, income), EDA_PAIRS):
        sns.histplot(data=df, x=x, y=y, bins=40, cmap="viridis", pmax=.8, ax=ax)
        ax.set_title(f"{x} и {y}")

    fields = [TARGET, *EDA_COLUMNS]
    sns.heatmap(df[fields].corr(), annot=True, fmt=".2f", cmap="BrBG",
                vmin=-1, vmax=1, cbar=False, ax=correlation)
    correlation.set_title("Корреляция Пирсона")
    correlation.tick_params(axis="x", labelrotation=25)
