from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .models import LinearRegression


def diagnose_data_and_residuals(
    clean_df: pd.DataFrame,
    oof_preds: np.ndarray,
    target_col: str,
) -> None:
    """Анализирует остатки бейзлайна, категории, даты и природу бимодальности таргета."""
    df = clean_df.copy()
    df["oof_pred"] = oof_preds
    df["residual"] = df[target_col] - df["oof_pred"]
    df["abs_err"] = df["residual"].abs()

    # 1. Проверка точных финансовых формул в данных
    valid_nw = df[["TotalAssets", "TotalLiabilities", "NetWorth"]].dropna()
    diff_nw = (valid_nw["TotalAssets"] - valid_nw["TotalLiabilities"]) - valid_nw["NetWorth"]
    print("=== ПРОВЕРКА ФИНАНСОВЫХ СВЯЗЕЙ ===")
    print(f"Median |(TotalAssets - TotalLiabilities) - NetWorth|: {diff_nw.abs().median():.4f}")
    print(f"Share where NetWorth == max(1000, Assets - Liab) roughly (|diff| < 5): {(diff_nw.abs() < 5).mean():.3f}")

    # 2. Влияние категориальных признаков и бинарных флагов на RiskScore
    print("\n=== СРЕДНИЙ RiskScore ПО КАТЕГОРИЯМ И ФЛАГАМ ===")
    cat_check = [
        "EducationLevel", "EmploymentStatus", "MaritalStatus",
        "HomeOwnershipStatus", "LoanPurpose", "BankruptcyHistory", "PreviousLoanDefaults",
    ]
    for col in cat_check:
        summary = df.groupby(col, dropna=False)[target_col].agg(["count", "mean", "std"]).round(2)
        print(f"\n--- {col} ---")
        print(summary)

    # 3. Влияние ApplicationDate
    dates = pd.to_datetime(df["ApplicationDate"], errors="coerce")
    print("\n=== КОРРЕЛЯЦИЯ ДАТЫ С RiskScore ===")
    print("Year corr: ", dates.dt.year.corr(df[target_col]))
    print("Month corr:", dates.dt.month.corr(df[target_col]))

    # 4. Что отличает два горба RiskScore (< 50 vs >= 50)?
    df["high_risk_regime"] = (df[target_col] >= 50).astype(int)
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    num_cols = [c for c in num_cols if c not in ("oof_pred", "residual", "abs_err", "high_risk_regime")]
    regime_means = df.groupby("high_risk_regime")[num_cols].median().T
    regime_means["ratio_high_to_low"] = (regime_means[1] / regime_means[0].replace(0, np.nan)).round(3)
    print("\n=== СРАВНЕНИЕ МЕДИАН ДВУХ РЕЖИМОВ RiskScore (<50 vs >=50) ===")
    print(regime_means.round(3).to_string())

    # 5. Графики остатков (показывают нелинейности, которые не видит прямая!)
    plot_cols = [
        "oof_pred", "CreditScore", "AnnualIncome", "MonthlyIncome",
        "BaseInterestRate", "InterestRate", "TotalDebtToIncomeRatio",
        "LoanAmount", "TotalAssets", "NetWorth",
    ]
    fig, axes = plt.subplots(5, 2, figsize=(14, 20))
    axes = axes.ravel()
    sample = df.sample(n=min(3000, len(df)), random_state=42)

    for idx, col in enumerate(plot_cols):
        ax = axes[idx]
        sns.scatterplot(
            data=sample,
            x=col,
            y="residual",
            alpha=0.35,
            s=15,
            ax=ax,
            color="steelblue",
        )
        ax.axhline(0, color="crimson", linestyle="--", linewidth=1.2)
        ax.set_title(f"Остаток (True - Pred) vs {col}", fontsize=11)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()

    # 6. График True vs Pred
    plt.figure(figsize=(6, 6))
    plt.scatter(sample["oof_pred"], sample[target_col], alpha=0.3, s=15)
    lims = [min(sample[target_col].min(), sample["oof_pred"].min()), max(sample[target_col].max(), sample["oof_pred"].max())]
    plt.plot(lims, lims, "r--", linewidth=1.5, label="Идеал (y = x)")
    plt.xlabel("OOF Предсказание")
    plt.ylabel("Истинный RiskScore")
    plt.title("Истина vs Предсказание (бейзлайн)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


class FeatureEngineerV1:
    """Базовый воспроизводимый пайплайн генерации признаков без утечки данных."""

    EDUCATION_MAP: dict[str, int] = {
        "High School": 0,
        "Associate": 1,
        "Bachelor": 2,
        "Master": 3,
        "Doctorate": 4,
    }
    NOMINAL_COLS: list[str] = [
        "EmploymentStatus",
        "MaritalStatus",
        "HomeOwnershipStatus",
        "LoanPurpose",
    ]
    LOG_COLS: list[str] = [
        "AnnualIncome",
        "MonthlyIncome",
        "LoanAmount",
        "MonthlyDebtPayments",
        "MonthlyLoanPayment",
        "SavingsAccountBalance",
        "CheckingAccountBalance",
        "TotalAssets",
        "TotalLiabilities",
        "NetWorth",
        "TotalDebtToIncomeRatio",
    ]

    def __init__(self) -> None:
        self.medians_: dict[str, float] = {}
        self.modes_: dict[str, str] = {}
        self.ohe_categories_: dict[str, list[str]] = {}
        self.feature_names_: list[str] = []

    def _build_base_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Детерминированные преобразования (без вычисления статистик по датасету)."""
        out = df.copy()

        # Дата -> числовые признаки
        if "ApplicationDate" in out.columns:
            dates = pd.to_datetime(out["ApplicationDate"], errors="coerce")
            out["AppYear"] = dates.dt.year.astype(float)
            out["AppMonth"] = dates.dt.month.astype(float)
            out = out.drop(columns=["ApplicationDate"])

        # Порядковое кодирование образования
        if "EducationLevel" in out.columns:
            out["EducationOrd"] = out["EducationLevel"].map(self.EDUCATION_MAP)
            out = out.drop(columns=["EducationLevel"])

        # Убираем служебные столбцы (если попали)
        for drop_col in ("ID", "RiskScore"):
            if drop_col in out.columns:
                out = out.drop(columns=[drop_col])

        return out

    def fit(self, train_df: pd.DataFrame) -> FeatureEngineerV1:
        work = self._build_base_features(train_df)

        # Фиксируем моды и списки категорий для One-Hot
        for col in self.NOMINAL_COLS:
            mode_val = work[col].mode(dropna=True)
            self.modes_[col] = str(mode_val.iloc[0]) if len(mode_val) > 0 else "Unknown"
            cats = sorted(work[col].fillna(self.modes_[col]).astype(str).unique().tolist())
            self.ohe_categories_[col] = cats

        # Применяем OHE + доменные фичи, чтобы запомнить медианы по итоговым числовым столбцам
        transformed_df = self._transform_dataframe(work, fit_mode=True)
        self.feature_names_ = transformed_df.columns.tolist()
        for col in self.feature_names_:
            self.medians_[col] = float(transformed_df[col].median())

        return self

    def _transform_dataframe(self, work: pd.DataFrame, fit_mode: bool = False) -> pd.DataFrame:
        df = work.copy()

        # One-Hot Encoding с фиксированными категориями (drop_first=False для стабильности с Ridge/pinv)
        for col in self.NOMINAL_COLS:
            filled = df[col].fillna(self.modes_[col]).astype(str)
            for cat in self.ohe_categories_[col]:
                df[f"{col}_{cat}"] = (filled == cat).astype(np.float64)
            df = df.drop(columns=[col])

        # Временное заполнение сырых пропусков для безопасного расчёта отношений
        # (В следующей итерации улучшим до линейного импьютера!)
        if not fit_mode:
            for col, med in self.medians_.items():
                if col in df.columns:
                    df[col] = df[col].fillna(med)
        else:
            for col in df.select_dtypes(include=[np.number]).columns:
                df[col] = df[col].fillna(df[col].median())

        # Логарифмы сильно скошенных финансовых величин
        for col in self.LOG_COLS:
            if col in df.columns:
                df[f"log_{col}"] = np.log1p(np.maximum(df[col], 0.0))

        # Доменные финансовые признаки
        df["InterestSpread"] = df["InterestRate"] - df["BaseInterestRate"]
        df["IncomeCappedDiff"] = df["AnnualIncome"] - 12.0 * df["MonthlyIncome"]
        df["MonthlyIncomeTrue"] = df["AnnualIncome"] / 12.0
        df["LoanToAnnualIncome"] = df["LoanAmount"] / (df["AnnualIncome"] + 1.0)
        df["AssetsToLiabilities"] = df["TotalAssets"] / (df["TotalLiabilities"] + 1.0)
        df["LiquidCash"] = df["SavingsAccountBalance"] + df["CheckingAccountBalance"]
        df["log_LiquidCash"] = np.log1p(np.maximum(df["LiquidCash"], 0.0))
        df["TotalMonthlyDebt"] = df["MonthlyDebtPayments"] + df["MonthlyLoanPayment"]
        df["DebtBurdenTrue"] = df["TotalMonthlyDebt"] / (df["MonthlyIncomeTrue"] + 1.0)

        return df

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        work = self._build_base_features(df)
        out = self._transform_dataframe(work, fit_mode=False)
        out = out[self.feature_names_]
        return out.to_numpy(dtype=np.float64)

    def fit_transform(self, train_df: pd.DataFrame) -> np.ndarray:
        return self.fit(train_df).transform(train_df)


class FeatureEngineerV2:
    """Продвинутый Feature Engineering для линейной регрессии:
    - Восстановление пропусков через финансовые формулы + LinearRegression
    - Кодирование категорий (Ordinal + One-Hot), удаление шумовых дат
    - Логарифмы, корни, полиномы 2-3 степени
    - Кусочно-линейные сплайны (Hinges) по квантилям
    - Попарные взаимодействия ключевых драйверов риска
    """

    EDUCATION_MAP: dict[str, int] = {
        "High School": 0,
        "Associate": 1,
        "Bachelor": 2,
        "Master": 3,
        "Doctorate": 4,
    }
    NOMINAL_COLS: list[str] = [
        "EmploymentStatus",
        "MaritalStatus",
        "HomeOwnershipStatus",
        "LoanPurpose",
    ]
    # Столбцы, которые никогда не имеют доп. пропусков (опора для линейного импьютера)
    COMPLETE_PREDICTORS: list[str] = [
        "Age",
        "AnnualIncome",
        "MonthlyIncome",
        "LoanDuration",
        "NumberOfDependents",
        "CreditCardUtilizationRate",
        "NumberOfOpenCreditLines",
        "NumberOfCreditInquiries",
        "DebtToIncomeRatio",
        "PreviousLoanDefaults",
        "PaymentHistory",
        "LengthOfCreditHistory",
        "SavingsAccountBalance",
        "TotalLiabilities",
        "UtilityBillsPaymentHistory",
        "JobTenure",
        "Experience",
        "InterestRate",
        "MonthlyLoanPayment",
        "TotalDebtToIncomeRatio",
    ]
    IMPUTE_LINEAR_COLS: list[str] = [
        "CreditScore",
        "BaseInterestRate",
        "LoanAmount",
        "MonthlyDebtPayments",
        "TotalAssets",
        "NetWorth",
        "CheckingAccountBalance",
        "BankruptcyHistory",
    ]
    SPLINE_COLS: list[str] = [
        "CreditScore",
        "AnnualIncome",
        "log_AnnualIncome",
        "MonthlyIncome",
        "BaseInterestRate",
        "InterestRate",
        "TotalDebtToIncomeRatio",
        "log_TotalDebtToIncomeRatio",
        "DebtToIncomeRatio",
        "LoanAmount",
        "log_LoanAmount",
        "MonthlyLoanPayment",
        "NetWorth",
        "log_NetWorth",
        "TotalAssets",
        "log_TotalAssets",
        "TotalLiabilities",
        "log_TotalLiabilities",
        "Age",
        "LengthOfCreditHistory",
        "PaymentHistory",
        "UtilityBillsPaymentHistory",
        "CreditCardUtilizationRate",
    ]
    INTERACTION_COLS: list[str] = [
        "CreditScore",
        "log_AnnualIncome",
        "MonthlyIncome",
        "InterestRate",
        "BaseInterestRate",
        "TotalDebtToIncomeRatio",
        "log_TotalDebtToIncomeRatio",
        "log_NetWorth",
        "log_TotalAssets",
        "log_LoanAmount",
        "BankruptcyHistory",
        "PreviousLoanDefaults",
        "UtilityBillsPaymentHistory",
        "PaymentHistory",
        "CreditCardUtilizationRate",
        "Age",
    ]

    def __init__(self, n_spline_knots: int = 7) -> None:
        self.n_spline_knots = n_spline_knots
        self.modes_: dict[str, str] = {}
        self.ohe_categories_: dict[str, list[str]] = {}
        self.medians_: dict[str, float] = {}
        self.imputers_: dict[str, tuple[LinearRegression, np.ndarray, np.ndarray]] = {}
        self.spline_knots_: dict[str, np.ndarray] = {}
        self.feature_names_: list[str] = []

    @staticmethod
    def _add_deterministic_finance_hints(df: pd.DataFrame) -> pd.DataFrame:
        """Вычисляет детерминированные финансовые подсказки на столбцах без пропусков."""
        out = df.copy()
        for drop_col in ("ID", "RiskScore", "ApplicationDate"):
            if drop_col in out.columns:
                out = out.drop(columns=[drop_col])

        if "EducationLevel" in out.columns:
            out["EducationOrd"] = out["EducationLevel"].map(FeatureEngineerV2.EDUCATION_MAP)
            out = out.drop(columns=["EducationLevel"])

        # Аннуитетная оценка суммы кредита из ежемесячного платежа, ставки и срока
        r = out["InterestRate"] / 12.0
        n = out["LoanDuration"]
        annuity_factor = ((1.0 + r) ** n - 1.0) / (r * (1.0 + r) ** n)
        out["EstimatedLoanAmount"] = out["MonthlyLoanPayment"] * annuity_factor

        # Оценка ежемесячных долгов из TotalDebtToIncomeRatio и дохода
        out["EstimatedMonthlyDebt"] = (
            out["TotalDebtToIncomeRatio"] * out["MonthlyIncome"] - out["MonthlyLoanPayment"]
        )
        out["MonthlyIncomeTrue"] = out["AnnualIncome"] / 12.0
        out["IncomeCappedDiff"] = out["AnnualIncome"] - 12.0 * out["MonthlyIncome"]
        return out

    def _get_imputer_matrix(self, df: pd.DataFrame) -> np.ndarray:
        cols = self.COMPLETE_PREDICTORS + [
            "EstimatedLoanAmount",
            "EstimatedMonthlyDebt",
            "MonthlyIncomeTrue",
            "IncomeCappedDiff",
            "EducationOrd",
        ]
        mat = df[cols].copy()
        for c in cols:
            mat[c] = mat[c].fillna(self.medians_.get(c, 0.0))
        # Добавим нелинейные признаки для более точного восстановления CreditScore/LoanAmount
        mat["log_AnnualIncome_imp"] = np.log1p(np.maximum(mat["AnnualIncome"], 0.0))
        mat["InterestRate_sq_imp"] = mat["InterestRate"] ** 2
        return mat.to_numpy(dtype=np.float64)

    def fit(self, train_df: pd.DataFrame) -> FeatureEngineerV2:
        work = self._add_deterministic_finance_hints(train_df)

        # 1. Фиксируем медианы опорных столбцов и моды категорий
        for col in work.select_dtypes(include=[np.number]).columns:
            self.medians_[col] = float(work[col].median())

        for col in self.NOMINAL_COLS:
            mode_val = work[col].mode(dropna=True)
            self.modes_[col] = str(mode_val.iloc[0]) if len(mode_val) > 0 else "Unknown"
            self.ohe_categories_[col] = sorted(
                work[col].fillna(self.modes_[col]).astype(str).unique().tolist()
            )

        # 2. Обучаем линейные регрессии для умного восстановления пропусков
        X_imp = self._get_imputer_matrix(work)
        imp_mean = np.mean(X_imp, axis=0)
        imp_std = np.where(np.std(X_imp, axis=0) == 0.0, 1.0, np.std(X_imp, axis=0))
        X_imp_sc = (X_imp - imp_mean) / imp_std

        for target in self.IMPUTE_LINEAR_COLS:
            valid_mask = work[target].notna().to_numpy()
            if valid_mask.sum() > 50 and (~valid_mask).sum() > 0:
                reg = LinearRegression(method="analytical", reg_type="l2", l2_reg=1e-3)
                reg.fit(X_imp_sc[valid_mask], work.loc[valid_mask, target].to_numpy(dtype=np.float64))
                self.imputers_[target] = (reg, imp_mean, imp_std)

        # 3. Прогоняем transform до сплайнов, чтобы зафиксировать узлы квантилей строго по train!
        base_df = self._apply_imputation_and_base(work)
        qs = np.linspace(0.1, 0.9, self.n_spline_knots)
        for col in self.SPLINE_COLS:
            if col in base_df.columns:
                knots = np.unique(np.quantile(base_df[col].to_numpy(dtype=np.float64), qs))
                self.spline_knots_[col] = knots

        full_df = self._add_splines_and_interactions(base_df)
        self.feature_names_ = full_df.columns.tolist()
        return self

    def _apply_imputation_and_base(self, work: pd.DataFrame) -> pd.DataFrame:
        df = work.copy()

        # Умное восстановление пропусков
        if self.imputers_:
            X_imp = self._get_imputer_matrix(df)
            for target, (reg, imp_mean, imp_std) in self.imputers_.items():
                miss_mask = df[target].isna().to_numpy()
                if miss_mask.any():
                    preds = reg.predict((X_imp[miss_mask] - imp_mean) / imp_std)
                    if target == "BankruptcyHistory":
                        preds = np.clip(preds, 0.0, 1.0)
                    elif target == "CreditScore":
                        preds = np.clip(preds, 300.0, 850.0)
                    elif target in ("BaseInterestRate", "LoanAmount", "CheckingAccountBalance", "TotalAssets", "NetWorth"):
                        preds = np.maximum(preds, 0.0)
                    df.loc[miss_mask, target] = preds

        # Финансовая согласованность NetWorth и TotalAssets при оставшихся пропусках
        for col, med in self.medians_.items():
            if col in df.columns and df[col].isna().any():
                df[col] = df[col].fillna(med)

        # One-Hot категорий
        for col in self.NOMINAL_COLS:
            filled = df[col].fillna(self.modes_[col]).astype(str)
            for cat in self.ohe_categories_[col]:
                df[f"{col}_{cat}"] = (filled == cat).astype(np.float64)
            df = df.drop(columns=[col])

        # Логарифмы и корни перекошенных величин
        log_candidates = [
            "AnnualIncome", "MonthlyIncome", "LoanAmount", "EstimatedLoanAmount",
            "MonthlyDebtPayments", "MonthlyLoanPayment", "SavingsAccountBalance",
            "CheckingAccountBalance", "TotalAssets", "TotalLiabilities", "NetWorth",
            "TotalDebtToIncomeRatio",
        ]
        for col in log_candidates:
            pos = np.maximum(df[col].to_numpy(dtype=np.float64), 0.0)
            df[f"log_{col}"] = np.log1p(pos)
            df[f"sqrt_{col}"] = np.sqrt(pos)

        # Доменные финансовые признаки
        df["InterestSpread"] = df["InterestRate"] - df["BaseInterestRate"]
        df["InterestRatio"] = df["InterestRate"] / (df["BaseInterestRate"] + 1e-6)
        df["LoanToAnnualIncome"] = df["LoanAmount"] / (df["AnnualIncome"] + 1.0)
        df["LoanToNetWorth"] = df["LoanAmount"] / (df["NetWorth"] + 1.0)
        df["AssetsToLiabilities"] = df["TotalAssets"] / (df["TotalLiabilities"] + 1.0)
        df["NetWorthDiff"] = df["TotalAssets"] - df["TotalLiabilities"] - df["NetWorth"]
        df["LiquidCash"] = df["SavingsAccountBalance"] + df["CheckingAccountBalance"]
        df["log_LiquidCash"] = np.log1p(np.maximum(df["LiquidCash"], 0.0))
        df["TotalMonthlyDebt"] = df["MonthlyDebtPayments"] + df["MonthlyLoanPayment"]
        df["DebtBurdenTrue"] = df["TotalMonthlyDebt"] / (df["MonthlyIncomeTrue"] + 1.0)
        df["AnnualIncomePerDependent"] = df["AnnualIncome"] / (df["NumberOfDependents"] + 1.0)
        df["CreditHistoryRatio"] = df["LengthOfCreditHistory"] / (df["Age"] + 1.0)
        df["ExperienceRatio"] = df["Experience"] / (df["Age"] + 1.0)

        # Флаги границ (полы и потолки, которые мы нашли на графиках остатков!)
        df["is_Income_Floor"] = (df["AnnualIncome"] <= 15005.0).astype(np.float64)
        df["is_MonthlyIncome_Capped"] = (df["MonthlyIncome"] >= 24995.0).astype(np.float64)
        df["is_CreditScore_Floor"] = (df["CreditScore"] <= 301.0).astype(np.float64)
        df["is_CreditScore_Ceil"] = (df["CreditScore"] >= 849.0).astype(np.float64)

        return df

    def _add_splines_and_interactions(self, base_df: pd.DataFrame) -> pd.DataFrame:
        extra_cols: dict[str, np.ndarray] = {}

        # Полиномы 2 и 3 степени + кусочно-линейные сплайны (Hinges)
        for col, knots in self.spline_knots_.items():
            vals = base_df[col].to_numpy(dtype=np.float64)
            extra_cols[f"{col}__sq"] = vals ** 2
            extra_cols[f"{col}__cu"] = vals ** 3
            for i, k in enumerate(knots):
                extra_cols[f"{col}__hinge_{i}"] = np.maximum(0.0, vals - k)

        # Попарные взаимодействия ключевых признаков
        inter_cols = [c for c in self.INTERACTION_COLS if c in base_df.columns]
        for i in range(len(inter_cols)):
            vi = base_df[inter_cols[i]].to_numpy(dtype=np.float64)
            for j in range(i + 1, len(inter_cols)):
                vj = base_df[inter_cols[j]].to_numpy(dtype=np.float64)
                extra_cols[f"{inter_cols[i]}__x__{inter_cols[j]}"] = vi * vj

        extra_df = pd.DataFrame(extra_cols, index=base_df.index)
        return pd.concat([base_df, extra_df], axis=1)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        work = self._add_deterministic_finance_hints(df)
        base_df = self._apply_imputation_and_base(work)
        full_df = self._add_splines_and_interactions(base_df)
        full_df = full_df[self.feature_names_]
        return full_df.to_numpy(dtype=np.float64)

    def fit_transform(self, train_df: pd.DataFrame) -> np.ndarray:
        return self.fit(train_df).transform(train_df)


# Добавь класс FeatureEngineerV3 в src/features.py

class FeatureEngineerV3(FeatureEngineerV2):
    """Улучшенная версия V3:
    - Убраны экстремальные степени (x^2, x^3) от сырых несжатых миллионов
    - Полиномы и плотные сплайны строятся только на ограниченных/логарифмированных признаках
    - Добавлены взаимодействия с категориями, флагами дефолтов и сроком кредита
    """

    SPLINE_COLS: list[str] = [
        "CreditScore",
        "log_AnnualIncome",
        "MonthlyIncome",
        "BaseInterestRate",
        "InterestRate",
        "log_TotalDebtToIncomeRatio",
        "DebtToIncomeRatio",
        "log_LoanAmount",
        "log_MonthlyLoanPayment",
        "log_NetWorth",
        "log_TotalAssets",
        "log_TotalLiabilities",
        "Age",
        "Experience",
        "LengthOfCreditHistory",
        "PaymentHistory",
        "UtilityBillsPaymentHistory",
        "CreditCardUtilizationRate",
        "LoanDuration",
        "InterestSpread",
    ]
    INTERACTION_COLS: list[str] = [
        "CreditScore",
        "log_AnnualIncome",
        "MonthlyIncome",
        "InterestRate",
        "BaseInterestRate",
        "log_TotalDebtToIncomeRatio",
        "DebtToIncomeRatio",
        "log_NetWorth",
        "log_TotalAssets",
        "log_TotalLiabilities",
        "log_LoanAmount",
        "LoanDuration",
        "BankruptcyHistory",
        "PreviousLoanDefaults",
        "UtilityBillsPaymentHistory",
        "PaymentHistory",
        "CreditCardUtilizationRate",
        "EducationOrd",
        "Age",
    ]

    def __init__(self, n_spline_knots: int = 11) -> None:
        super().__init__(n_spline_knots=n_spline_knots)
        self.poly_means_: dict[str, float] = {}
        self.poly_stds_: dict[str, float] = {}

    def fit(self, train_df: pd.DataFrame) -> FeatureEngineerV3:
        work = self._add_deterministic_finance_hints(train_df)

        for col in work.select_dtypes(include=[np.number]).columns:
            self.medians_[col] = float(work[col].median())

        for col in self.NOMINAL_COLS:
            mode_val = work[col].mode(dropna=True)
            self.modes_[col] = str(mode_val.iloc[0]) if len(mode_val) > 0 else "Unknown"
            self.ohe_categories_[col] = sorted(
                work[col].fillna(self.modes_[col]).astype(str).unique().tolist()
            )

        X_imp = self._get_imputer_matrix(work)
        imp_mean = np.mean(X_imp, axis=0)
        imp_std = np.where(np.std(X_imp, axis=0) == 0.0, 1.0, np.std(X_imp, axis=0))
        X_imp_sc = (X_imp - imp_mean) / imp_std

        for target in self.IMPUTE_LINEAR_COLS:
            valid_mask = work[target].notna().to_numpy()
            if valid_mask.sum() > 50 and (~valid_mask).sum() > 0:
                reg = LinearRegression(method="analytical", reg_type="l2", l2_reg=1e-3)
                reg.fit(X_imp_sc[valid_mask], work.loc[valid_mask, target].to_numpy(dtype=np.float64))
                self.imputers_[target] = (reg, imp_mean, imp_std)

        base_df = self._apply_imputation_and_base(work)

        # Фиксируем узлы квантилей строго на чистом/логарифмированном масштабе
        qs = np.linspace(0.05, 0.95, self.n_spline_knots)
        for col in self.SPLINE_COLS:
            if col in base_df.columns:
                vals = base_df[col].to_numpy(dtype=np.float64)
                self.spline_knots_[col] = np.unique(np.quantile(vals, qs))

        # Центрируем и масштабируем признаки для полиномов/взаимодействий (чтобы x^3 и x*y были без перекоса!)
        for col in set(self.SPLINE_COLS + self.INTERACTION_COLS):
            if col in base_df.columns:
                vals = base_df[col].to_numpy(dtype=np.float64)
                self.poly_means_[col] = float(np.mean(vals))
                s = float(np.std(vals))
                self.poly_stds_[col] = s if s > 0 else 1.0

        full_df = self._add_splines_and_interactions(base_df)
        self.feature_names_ = full_df.columns.tolist()
        return self

    def _add_splines_and_interactions(self, base_df: pd.DataFrame) -> pd.DataFrame:
        extra_cols: dict[str, np.ndarray] = {}

        for col, knots in self.spline_knots_.items():
            raw_vals = base_df[col].to_numpy(dtype=np.float64)
            z_vals = (raw_vals - self.poly_means_[col]) / self.poly_stds_[col]
            extra_cols[f"{col}__z_sq"] = z_vals ** 2
            extra_cols[f"{col}__z_cu"] = z_vals ** 3
            for i, k in enumerate(knots):
                extra_cols[f"{col}__hinge_{i}"] = np.maximum(0.0, raw_vals - k)

        inter_cols = [c for c in self.INTERACTION_COLS if c in base_df.columns]
        z_cache = {
            c: (base_df[c].to_numpy(dtype=np.float64) - self.poly_means_[c]) / self.poly_stds_[c]
            for c in inter_cols
        }
        for i in range(len(inter_cols)):
            ci = inter_cols[i]
            zi = z_cache[ci]
            for j in range(i + 1, len(inter_cols)):
                cj = inter_cols[j]
                extra_cols[f"{ci}__x__{cj}"] = zi * z_cache[cj]

        extra_df = pd.DataFrame(extra_cols, index=base_df.index)
        return pd.concat([base_df, extra_df], axis=1)


class FeatureEngineerV4(FeatureEngineerV2):
    """Очищенная от шума версия V4:
    - Сплайны и полиномы строятся ТОЛЬКО для реальных драйверов риска (из Спирмена)
    - Точечные 2D-взаимодействия шарниров (hinge*hinge) для Топ-6 гигантов
    - Смешанные взаимодействия (z_i^2 * z_j) для Топ-6
    """

    SPLINE_COLS: list[str] = [
        "CreditScore",
        "log_AnnualIncome",
        "AnnualIncome",
        "MonthlyIncome",
        "BaseInterestRate",
        "InterestRate",
        "InterestSpread",
        "log_TotalDebtToIncomeRatio",
        "DebtToIncomeRatio",
        "log_NetWorth",
        "log_TotalAssets",
        "log_LoanAmount",
        "log_MonthlyLoanPayment",
        "LengthOfCreditHistory",
        "CreditCardUtilizationRate",
    ]
    INTERACTION_COLS: list[str] = [
        "CreditScore",
        "log_AnnualIncome",
        "MonthlyIncome",
        "InterestRate",
        "BaseInterestRate",
        "log_TotalDebtToIncomeRatio",
        "DebtToIncomeRatio",
        "log_NetWorth",
        "log_TotalAssets",
        "log_LoanAmount",
        "MonthlyLoanPayment",
        "BankruptcyHistory",
        "PreviousLoanDefaults",
        "CreditCardUtilizationRate",
        "EducationOrd",
    ]
    TOP_2D_COLS: list[str] = [
        "CreditScore",
        "log_AnnualIncome",
        "MonthlyIncome",
        "InterestRate",
        "log_TotalDebtToIncomeRatio",
        "log_NetWorth",
    ]

    def __init__(self, n_spline_knots: int = 13) -> None:
        super().__init__(n_spline_knots=n_spline_knots)
        self.poly_means_: dict[str, float] = {}
        self.poly_stds_: dict[str, float] = {}
        self.top2d_knots_: dict[str, np.ndarray] = {}

    def _apply_imputation_and_base(self, work: pd.DataFrame) -> pd.DataFrame:
        df = super()._apply_imputation_and_base(work)
        # Добавляем ещё несколько точных финансовых отношений
        df["DisposableIncome"] = df["MonthlyIncome"] - df["TotalMonthlyDebt"]
        df["log_DisposableIncome"] = np.log1p(np.maximum(df["DisposableIncome"], 0.0))
        df["CreditToRate"] = df["CreditScore"] / (df["InterestRate"] + 0.01)
        df["IncomeToTDTI"] = df["log_AnnualIncome"] / (df["log_TotalDebtToIncomeRatio"] + 0.1)
        df["NetWorthToLoan"] = df["NetWorth"] / (df["LoanAmount"] + 1.0)
        df["log_NetWorthToLoan"] = np.log1p(np.maximum(df["NetWorthToLoan"], 0.0))
        return df

    def fit(self, train_df: pd.DataFrame) -> FeatureEngineerV4:
        work = self._add_deterministic_finance_hints(train_df)

        for col in work.select_dtypes(include=[np.number]).columns:
            self.medians_[col] = float(work[col].median())

        for col in self.NOMINAL_COLS:
            mode_val = work[col].mode(dropna=True)
            self.modes_[col] = str(mode_val.iloc[0]) if len(mode_val) > 0 else "Unknown"
            self.ohe_categories_[col] = sorted(
                work[col].fillna(self.modes_[col]).astype(str).unique().tolist()
            )

        X_imp = self._get_imputer_matrix(work)
        imp_mean = np.mean(X_imp, axis=0)
        imp_std = np.where(np.std(X_imp, axis=0) == 0.0, 1.0, np.std(X_imp, axis=0))
        X_imp_sc = (X_imp - imp_mean) / imp_std

        for target in self.IMPUTE_LINEAR_COLS:
            valid_mask = work[target].notna().to_numpy()
            if valid_mask.sum() > 50 and (~valid_mask).sum() > 0:
                reg = LinearRegression(method="analytical", reg_type="l2", l2_reg=1e-3)
                reg.fit(X_imp_sc[valid_mask], work.loc[valid_mask, target].to_numpy(dtype=np.float64))
                self.imputers_[target] = (reg, imp_mean, imp_std)

        base_df = self._apply_imputation_and_base(work)

        qs = np.linspace(0.05, 0.95, self.n_spline_knots)
        for col in self.SPLINE_COLS:
            if col in base_df.columns:
                vals = base_df[col].to_numpy(dtype=np.float64)
                self.spline_knots_[col] = np.unique(np.quantile(vals, qs))

        for col in set(self.SPLINE_COLS + self.INTERACTION_COLS + self.TOP_2D_COLS):
            if col in base_df.columns:
                vals = base_df[col].to_numpy(dtype=np.float64)
                self.poly_means_[col] = float(np.mean(vals))
                s = float(np.std(vals))
                self.poly_stds_[col] = s if s > 0 else 1.0

        # Узлы для 2D-сплайнов (4 квантиля на каждый из Топ-6 признаков)
        qs_2d = np.array([0.2, 0.4, 0.6, 0.8])
        for col in self.TOP_2D_COLS:
            z_vals = (base_df[col].to_numpy(dtype=np.float64) - self.poly_means_[col]) / self.poly_stds_[col]
            self.top2d_knots_[col] = np.unique(np.quantile(z_vals, qs_2d))

        full_df = self._add_splines_and_interactions(base_df)
        self.feature_names_ = full_df.columns.tolist()
        return self

    def _add_splines_and_interactions(self, base_df: pd.DataFrame) -> pd.DataFrame:
        extra_cols: dict[str, np.ndarray] = {}

        # 1. 1D-сплайны и полиномы только для важных драйверов
        for col, knots in self.spline_knots_.items():
            raw_vals = base_df[col].to_numpy(dtype=np.float64)
            z_vals = (raw_vals - self.poly_means_[col]) / self.poly_stds_[col]
            extra_cols[f"{col}__z_sq"] = z_vals ** 2
            extra_cols[f"{col}__z_cu"] = z_vals ** 3
            for i, k in enumerate(knots):
                extra_cols[f"{col}__hinge_{i}"] = np.maximum(0.0, raw_vals - k)

        # 2. Попарные линейные взаимодействия важных признаков
        inter_cols = [c for c in self.INTERACTION_COLS if c in base_df.columns]
        z_cache = {
            c: (base_df[c].to_numpy(dtype=np.float64) - self.poly_means_[c]) / self.poly_stds_[c]
            for c in set(inter_cols + self.TOP_2D_COLS)
        }
        for i in range(len(inter_cols)):
            ci = inter_cols[i]
            zi = z_cache[ci]
            for j in range(i + 1, len(inter_cols)):
                cj = inter_cols[j]
                extra_cols[f"{ci}__x__{cj}"] = zi * z_cache[cj]

        # 3. Точечные 2D-сплайны (hinge_i * hinge_j) и квадратичные взаимодействия (z_i^2 * z_j) для Топ-6
        top_hinges: dict[str, list[np.ndarray]] = {}
        for col in self.TOP_2D_COLS:
            z_v = z_cache[col]
            top_hinges[col] = [np.maximum(0.0, z_v - k) for k in self.top2d_knots_[col]]

        for i in range(len(self.TOP_2D_COLS)):
            ci = self.TOP_2D_COLS[i]
            zi = z_cache[ci]
            for j in range(i + 1, len(self.TOP_2D_COLS)):
                cj = self.TOP_2D_COLS[j]
                zj = z_cache[cj]
                extra_cols[f"{ci}_sq_x_{cj}"] = (zi ** 2) * zj
                extra_cols[f"{ci}_x_{cj}_sq"] = zi * (zj ** 2)
                for hi_idx, hi in enumerate(top_hinges[ci]):
                    for hj_idx, hj in enumerate(top_hinges[cj]):
                        extra_cols[f"{ci}_h{hi_idx}_x_{cj}_h{hj_idx}"] = hi * hj

        extra_df = pd.DataFrame(extra_cols, index=base_df.index)
        return pd.concat([base_df, extra_df], axis=1)


class FeatureEngineerV5(FeatureEngineerV2):
    """Стабильная версия V5 без кубических взрывов:
    - Winsorization (клиппинг экстремальных выбросов в признаках по [0.2%, 99.8%] train)
    - Эмпирические квантильные признаки (CDF в [0, 1]) и ограниченные tanh(z) вместо кубов
    - Расширенные 2D-взаимодействия с DebtToIncomeRatio, BankruptcyHistory, PreviousLoanDefaults
    """

    SPLINE_COLS: list[str] = [
        "CreditScore",
        "log_AnnualIncome",
        "MonthlyIncome",
        "BaseInterestRate",
        "InterestRate",
        "InterestSpread",
        "log_TotalDebtToIncomeRatio",
        "DebtToIncomeRatio",
        "log_NetWorth",
        "log_TotalAssets",
        "log_LoanAmount",
        "log_MonthlyLoanPayment",
        "LengthOfCreditHistory",
        "CreditCardUtilizationRate",
    ]
    CDF_COLS: list[str] = [
        "CreditScore",
        "AnnualIncome",
        "MonthlyIncome",
        "InterestRate",
        "BaseInterestRate",
        "TotalDebtToIncomeRatio",
        "DebtToIncomeRatio",
        "NetWorth",
        "TotalAssets",
        "TotalLiabilities",
        "LoanAmount",
        "MonthlyLoanPayment",
    ]
    INTERACTION_COLS: list[str] = [
        "CreditScore",
        "log_AnnualIncome",
        "MonthlyIncome",
        "InterestRate",
        "BaseInterestRate",
        "log_TotalDebtToIncomeRatio",
        "DebtToIncomeRatio",
        "log_NetWorth",
        "log_TotalAssets",
        "log_LoanAmount",
        "MonthlyLoanPayment",
        "BankruptcyHistory",
        "PreviousLoanDefaults",
        "CreditCardUtilizationRate",
        "EducationOrd",
        "EmploymentStatus_Unemployed",
    ]
    TOP_2D_COLS: list[str] = [
        "CreditScore",
        "log_AnnualIncome",
        "InterestRate",
        "log_TotalDebtToIncomeRatio",
        "DebtToIncomeRatio",
        "log_NetWorth",
        "BankruptcyHistory",
    ]

    def __init__(self, n_spline_knots: int = 12) -> None:
        super().__init__(n_spline_knots=n_spline_knots)
        self.clip_bounds_: dict[str, tuple[float, float]] = {}
        self.cdf_grids_: dict[str, np.ndarray] = {}
        self.poly_means_: dict[str, float] = {}
        self.poly_stds_: dict[str, float] = {}
        self.top2d_knots_: dict[str, np.ndarray] = {}

    def _apply_imputation_and_base(self, work: pd.DataFrame) -> pd.DataFrame:
        df = super()._apply_imputation_and_base(work)

        # Winsorization (применяем зафиксированные в fit границы)
        for col, (lo, hi) in self.clip_bounds_.items():
            if col in df.columns:
                df[col] = np.clip(df[col].to_numpy(dtype=np.float64), lo, hi)

        # Точные финансовые отношения
        df["DisposableIncome"] = df["MonthlyIncome"] - df["TotalMonthlyDebt"]
        df["log_DisposableIncome"] = np.log1p(np.maximum(df["DisposableIncome"], 0.0))
        df["CreditToRate"] = df["CreditScore"] / (df["InterestRate"] + 0.01)
        df["IncomeToTDTI"] = df["log_AnnualIncome"] / (df["log_TotalDebtToIncomeRatio"] + 0.1)
        df["NetWorthToLoan"] = df["NetWorth"] / (df["LoanAmount"] + 1.0)
        df["log_NetWorthToLoan"] = np.log1p(np.maximum(df["NetWorthToLoan"], 0.0))
        df["HasIncomeMismatch"] = (
            np.abs(df["MonthlyIncome"] - np.minimum(df["AnnualIncome"] / 12.0, 25000.0)) > 5.0
        ).astype(np.float64)
        df["EffectiveMonthlyIncome"] = np.minimum(df["AnnualIncome"] / 12.0, 25000.0)
        return df

    def fit(self, train_df: pd.DataFrame) -> FeatureEngineerV5:
        work = self._add_deterministic_finance_hints(train_df)

        for col in work.select_dtypes(include=[np.number]).columns:
            self.medians_[col] = float(work[col].median())

        for col in self.NOMINAL_COLS:
            mode_val = work[col].mode(dropna=True)
            self.modes_[col] = str(mode_val.iloc[0]) if len(mode_val) > 0 else "Unknown"
            self.ohe_categories_[col] = sorted(
                work[col].fillna(self.modes_[col]).astype(str).unique().tolist()
            )

        X_imp = self._get_imputer_matrix(work)
        imp_mean = np.mean(X_imp, axis=0)
        imp_std = np.where(np.std(X_imp, axis=0) == 0.0, 1.0, np.std(X_imp, axis=0))
        X_imp_sc = (X_imp - imp_mean) / imp_std

        for target in self.IMPUTE_LINEAR_COLS:
            valid_mask = work[target].notna().to_numpy()
            if valid_mask.sum() > 50 and (~valid_mask).sum() > 0:
                reg = LinearRegression(method="analytical", reg_type="l2", l2_reg=1e-3)
                reg.fit(X_imp_sc[valid_mask], work.loc[valid_mask, target].to_numpy(dtype=np.float64))
                self.imputers_[target] = (reg, imp_mean, imp_std)

        # Первый проход без клиппинга, чтобы определить границы Winsorization на базе train
        base_raw = self._apply_imputation_and_base(work)
        clip_candidates = [
            "AnnualIncome", "TotalAssets", "TotalLiabilities", "NetWorth",
            "LoanAmount", "MonthlyDebtPayments", "MonthlyLoanPayment",
            "TotalDebtToIncomeRatio", "InterestRate", "BaseInterestRate",
            "SavingsAccountBalance", "CheckingAccountBalance",
        ]
        for col in clip_candidates:
            vals = base_raw[col].to_numpy(dtype=np.float64)
            self.clip_bounds_[col] = (float(np.quantile(vals, 0.001)), float(np.quantile(vals, 0.998)))

        base_df = self._apply_imputation_and_base(work)

        # Эмпирические сетки для CDF-признаков (1000 точек)
        for col in self.CDF_COLS:
            sorted_vals = np.sort(base_df[col].to_numpy(dtype=np.float64))
            idx = np.linspace(0, len(sorted_vals) - 1, min(1000, len(sorted_vals)), dtype=int)
            self.cdf_grids_[col] = sorted_vals[idx]

        qs = np.linspace(0.05, 0.95, self.n_spline_knots)
        for col in self.SPLINE_COLS:
            if col in base_df.columns:
                self.spline_knots_[col] = np.unique(np.quantile(base_df[col].to_numpy(dtype=np.float64), qs))

        for col in set(self.SPLINE_COLS + self.INTERACTION_COLS + self.TOP_2D_COLS):
            if col in base_df.columns:
                vals = base_df[col].to_numpy(dtype=np.float64)
                self.poly_means_[col] = float(np.mean(vals))
                s = float(np.std(vals))
                self.poly_stds_[col] = s if s > 0 else 1.0

        qs_2d = np.array([0.2, 0.5, 0.8])
        for col in self.TOP_2D_COLS:
            if col == "BankruptcyHistory":
                continue
            z_vals = (base_df[col].to_numpy(dtype=np.float64) - self.poly_means_[col]) / self.poly_stds_[col]
            self.top2d_knots_[col] = np.unique(np.quantile(z_vals, qs_2d))

        full_df = self._add_splines_and_interactions(base_df)
        self.feature_names_ = full_df.columns.tolist()
        return self

    def _add_splines_and_interactions(self, base_df: pd.DataFrame) -> pd.DataFrame:
        extra_cols: dict[str, np.ndarray] = {}

        # 1. CDF-признаки (строго в [0, 1] — идеально против хвостов!)
        for col, grid in self.cdf_grids_.items():
            p_grid = np.linspace(0.0, 1.0, len(grid))
            cdf_vals = np.interp(base_df[col].to_numpy(dtype=np.float64), grid, p_grid)
            extra_cols[f"cdf_{col}"] = cdf_vals
            extra_cols[f"cdf_{col}_sq"] = cdf_vals ** 2

        # 2. 1D-сплайны + ограниченный tanh (БЕЗ кубов!)
        for col, knots in self.spline_knots_.items():
            raw_vals = base_df[col].to_numpy(dtype=np.float64)
            z_vals = (raw_vals - self.poly_means_[col]) / self.poly_stds_[col]
            extra_cols[f"{col}__tanh"] = np.tanh(z_vals)
            extra_cols[f"{col}__z_sq"] = np.clip(z_vals ** 2, 0.0, 25.0)
            for i, k in enumerate(knots):
                extra_cols[f"{col}__hinge_{i}"] = np.maximum(0.0, raw_vals - k)

        # 3. Линейные попарные взаимодействия
        inter_cols = [c for c in self.INTERACTION_COLS if c in base_df.columns]
        z_cache = {
            c: (base_df[c].to_numpy(dtype=np.float64) - self.poly_means_[c]) / self.poly_stds_[c]
            for c in set(inter_cols + self.TOP_2D_COLS)
        }
        for i in range(len(inter_cols)):
            ci = inter_cols[i]
            zi = z_cache[ci]
            for j in range(i + 1, len(inter_cols)):
                cj = inter_cols[j]
                extra_cols[f"{ci}__x__{cj}"] = zi * z_cache[cj]

        # 4. 2D-сплайны для Топ-6 + взаимодействия BankruptcyHistory со сплайнами
        top_hinges: dict[str, list[np.ndarray]] = {}
        for col, knots in self.top2d_knots_.items():
            z_v = z_cache[col]
            top_hinges[col] = [np.maximum(0.0, z_v - k) for k in knots]

        cols_2d = list(self.top2d_knots_.keys())
        bankr = base_df["BankruptcyHistory"].to_numpy(dtype=np.float64)
        for col in cols_2d:
            for hi_idx, hi in enumerate(top_hinges[col]):
                extra_cols[f"Bankr_x_{col}_h{hi_idx}"] = bankr * hi

        for i in range(len(cols_2d)):
            ci = cols_2d[i]
            for j in range(i + 1, len(cols_2d)):
                cj = cols_2d[j]
                for hi_idx, hi in enumerate(top_hinges[ci]):
                    for hj_idx, hj in enumerate(top_hinges[cj]):
                        extra_cols[f"{ci}_h{hi_idx}_x_{cj}_h{hj_idx}"] = hi * hj

        extra_df = pd.DataFrame(extra_cols, index=base_df.index)
        return pd.concat([base_df, extra_df], axis=1)
