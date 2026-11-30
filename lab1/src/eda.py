from typing import Sequence
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def plot_target_distribution(
    df: pd.DataFrame,
    target_col: str = "RiskScore"
) -> None:
    """Строит гистограмму и boxplot распределения целевой переменной."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3))
    sns.histplot(data=df, x=target_col, bins=30, ax=axes[0])
    sns.boxplot(data=df, x=target_col, ax=axes[1])
    fig.tight_layout()
    plt.show()


def plot_feature_relationships(
    df: pd.DataFrame,
    feature_pairs: Sequence[tuple[str, str]],
    target_col: str = "RiskScore"
) -> None:
    """Строит диаграммы рассеяния (scatter plots) для выбранных пар признаков."""
    for x, y in feature_pairs:
        plt.figure(figsize=(6, 4))
        sns.scatterplot(data=df, x=x, y=y, hue=target_col, alpha=0.5, s=15)
        plt.tight_layout()
        plt.show()


def plot_correlation_matrix(
    df: pd.DataFrame,
    method: str = "pearson"
) -> None:
    """Строит тепловую карту (heatmap) матрицы корреляций числовых признаков."""
    corr = df.select_dtypes("number").corr(method=method)
    size = max(6, len(corr) * 0.4)
    plt.figure(figsize=(size, size))
    sns.heatmap(corr, cmap="coolwarm", center=0, vmin=-1, vmax=1, square=True,
                xticklabels=True, yticklabels=True)
    plt.tight_layout()
    plt.show()
