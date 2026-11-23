from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def print_dataset_overview(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str,
) -> None:
    """Выводит базовую диагностику train и test: формы, дубликаты, пустые строки и типы."""
    print("=== ОБЗОР ДАТАСЕТОВ ===")
    print(f"Train shape: {train_df.shape} | Test shape: {test_df.shape}")
    print(f"Полных дубликатов в train: {train_df.duplicated().sum()}")
    print(f"Полных дубликатов в test:  {test_df.duplicated().sum()}")

    # Проверяем строки, где отсутствует целевая переменная
    missing_target = train_df[target_col].isna()
    print(f"\nСтрок с NaN в {target_col}: {missing_target.sum()}")
    if missing_target.sum() > 0:
        non_null_in_missing_target = (
            train_df.loc[missing_target].notna().sum(axis=1).max()
        )
        print(
            "Максимум заполненных столбцов среди строк с NaN в таргете: "
            f"{non_null_in_missing_target} из {train_df.shape[1]}"
        )

    print("\n=== ПРОПУСКИ В TRAIN (где > 0) ===")
    missing_train = train_df.isna().sum()
    print(missing_train[missing_train > 0])

    print("\n=== КАТЕГОРИАЛЬНЫЕ ПРИЗНАКИ ===")
    cat_cols = train_df.select_dtypes(include=["object", "category"]).columns.tolist()
    for col in cat_cols:
        if col == "ApplicationDate":
            dates_train = pd.to_datetime(train_df[col], errors="coerce")
            dates_test = pd.to_datetime(test_df[col], errors="coerce")
            print(
                f"{col}: train [{dates_train.min()} .. {dates_train.max()}], "
                f"test [{dates_test.min()} .. {dates_test.max()}]"
            )
        else:
            print(f"{col} (unique={train_df[col].nunique()}): {train_df[col].dropna().unique().tolist()}")


def print_numeric_diagnostics(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str,
) -> pd.DataFrame:
    """Сравнивает статистики числовых столбцов (min, median, max, skew) в train и test."""
    num_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()
    stats = []
    for col in num_cols:
        tr = train_df[col].dropna()
        row = {
            "feature": col,
            "train_min": tr.min(),
            "train_q01": tr.quantile(0.01),
            "train_median": tr.median(),
            "train_q99": tr.quantile(0.99),
            "train_max": tr.max(),
            "train_skew": tr.skew(),
        }
        if col != target_col and col in test_df.columns:
            te = test_df[col].dropna()
            row["test_min"] = te.min()
            row["test_median"] = te.median()
            row["test_max"] = te.max()
        stats.append(row)

    stats_df = pd.DataFrame(stats).set_index("feature")
    return stats_df.round(3)


def plot_target_distribution(df: pd.DataFrame, target_col: str) -> None:
    """Строит гистограмму + KDE и Boxplot для целевой переменной."""
    target = df[target_col].dropna()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    sns.histplot(target, bins=50, kde=True, ax=axes[0], color="steelblue")
    axes[0].set_title(f"Распределение {target_col}", fontsize=13)
    axes[0].set_xlabel(target_col)
    axes[0].set_ylabel("Количество")
    axes[0].grid(alpha=0.3)

    sns.boxplot(x=target, ax=axes[1], color="lightcoral")
    axes[1].set_title(f"Boxplot {target_col} (поиск выбросов)", fontsize=13)
    axes[1].set_xlabel(target_col)
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.show()

    print(f"Статистика {target_col}:")
    print(target.describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]))


def plot_correlation_analysis(
    df: pd.DataFrame,
    target_col: str,
    top_n: int = 15,
) -> None:
    """Строит обзорную матрицу корреляций и топ корреляций признаков с таргетом."""
    num_df = df.select_dtypes(include=[np.number])
    corr_matrix = num_df.corr(method="pearson")

    # 1. Обзорная матрица корреляций
    plt.figure(figsize=(14, 11))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(
        corr_matrix,
        mask=mask,
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.3,
    )
    plt.title("Матрица корреляций Пирсона (числовые признаки)", fontsize=14)
    plt.tight_layout()
    plt.show()

    # 2. Топ корреляций с целевой переменной
    target_corr = (
        corr_matrix[target_col]
        .drop(labels=[target_col])
        .dropna()
        .sort_values(key=lambda s: s.abs(), ascending=False)
    )

    top_corr = target_corr.head(top_n)
    plt.figure(figsize=(10, 6))
    colors = ["crimson" if v < 0 else "seagreen" for v in top_corr.values]
    sns.barplot(x=top_corr.values, y=top_corr.index, palette=colors, hue=top_corr.index, legend=False)
    plt.axvline(0, color="black", linewidth=0.8)
    plt.title(f"Топ-{top_n} признаков по модулю корреляции с {target_col}", fontsize=13)
    plt.xlabel("Корреляция Пирсона")
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.show()

    # 3. Выводим пары признаков с экстремальной мультиколлинеарностью (|r| > 0.8)
    print("\n=== ПАРЫ ПРИЗНАКОВ С ВЫСОКОЙ КОРРЕЛЯЦИЕЙ (|r| > 0.80) ===")
    cols = corr_matrix.columns
    found = False
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = corr_matrix.iloc[i, j]
            if abs(val) > 0.80 and cols[i] != target_col and cols[j] != target_col:
                print(f"{cols[i]} <--> {cols[j]}: r = {val:.4f}")
                found = True
    if not found:
        print("Пар с |r| > 0.80 не найдено.")


def plot_feature_relationships(
    df: pd.DataFrame,
    pairs: list[tuple[str, str]],
    hue_col: str | None = None,
) -> None:
    """Строит scatter plots для заданных пар признаков (или признак vs таргет)."""
    n_plots = len(pairs)
    n_cols = 2
    n_rows = (n_plots + 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 5 * n_rows))
    axes = np.atleast_1d(axes).ravel()

    sample_df = df.sample(n=min(3000, len(df)), random_state=42)

    for idx, (x_col, y_col) in enumerate(pairs):
        ax = axes[idx]
        sns.scatterplot(
            data=sample_df,
            x=x_col,
            y=y_col,
            hue=hue_col,
            alpha=0.45,
            s=20,
            ax=ax,
            palette="viridis" if hue_col else None,
            legend=False,
        )
        ax.set_title(f"{y_col} vs {x_col}", fontsize=12)
        ax.grid(alpha=0.3)

    # Скрываем лишние оси, если графиков нечётное количество
    for idx in range(n_plots, len(axes)):
        axes[idx].set_visible(False)

    plt.tight_layout()
    plt.show()
