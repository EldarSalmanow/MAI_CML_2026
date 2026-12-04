import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .preprocessing import TARGET


def plot_eda(train: pd.DataFrame):
    """Показывает баланс, связи признаков и корреляции на обучающей части."""
    _, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    sns.countplot(data=train, x=TARGET, color="steelblue", ax=axes[0])
    axes[0].set(ylabel="Число заявок", title="Распределение классов")
    sample = train.sample(min(len(train), 2000), random_state=42)
    pairs = [("AnnualIncome", "CreditScore"), ("MonthlyIncome", "TotalDebtToIncomeRatio")]
    for ax, (x, y) in zip(axes[1:], pairs):
        sns.scatterplot(data=sample, x=x, y=y, hue=TARGET, alpha=0.4, s=12, ax=ax)
    axes[2].set(xscale="log", yscale="log")
    plt.show()

    columns = ["CreditScore", "AnnualIncome", "InterestRate", "LoanAmount",
               "TotalDebtToIncomeRatio", "NetWorth", TARGET]
    _, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    sns.heatmap(train[columns].corr(), annot=True, fmt=".2f", vmin=-1, vmax=1, cmap="vlag", ax=ax)
    plt.show()
