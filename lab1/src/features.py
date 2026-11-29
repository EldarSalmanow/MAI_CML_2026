import numpy as np
import pandas as pd
from scipy.special import ndtr

from .config import DATE, FeatureConfig
from .models import LinearRegressionCustom


def financial_margin(x, month, config):
    education = x["EducationLevel"].map(dict(config.education_weights)).fillna(0)
    affordability = (
        (x["CreditScore"] - config.credit_reference) / 250
        - 12 * x["MonthlyIncome"] / config.annual_income_reference
        + 2 * (x["TotalDebtToIncomeRatio"] - config.debt_ratio_reference)
        + (x["LoanAmount"] - config.loan_reference) / 90_000
        + 10 * (x["InterestRate"] - config.rate_reference)
    )
    history = (
        0.5 * x["BankruptcyHistory"]
        + 0.3 * x["PreviousLoanDefaults"]
        - x["PaymentHistory"] / 120
        - x["LengthOfCreditHistory"] / 60
    )
    household = (
        0.2 * (x["EmploymentStatus"] == "Unemployed")
        - 0.1 * x["HomeOwnershipStatus"].isin(["Own", "Mortgage"])
        - (x["TotalAssets"] - x["TotalLiabilities"]).clip(lower=config.equity_floor) / 500_000
        + np.abs(x["Age"] - config.age_reference) / 100
        - x["Experience"] / 200
        + education
        - 0.1 * month.between(*config.warm_months)
    )
    return affordability + history + household


def score_basis(x, config=FeatureConfig()):
    levels = pd.DataFrame(
        {col: np.searchsorted(cuts, x[col], side="right") for col, cuts in config.bands},
        index=x.index,
    )
    levels["bankruptcy"] = x["BankruptcyHistory"]
    levels["default"] = x["PreviousLoanDefaults"]
    levels["employed"] = (x["EmploymentStatus"] == "Employed").astype(float)

    points = levels.to_numpy() @ np.asarray(config.band_weights)
    adjustment = (
        0.1 * (x["SavingsAccountBalance"] / 10_000).clip(upper=config.savings_adjustment_cap)
        - 0.45 * (x["CreditCardUtilizationRate"] - config.utilization_reference)
        + 0.009 * (x["Age"] - config.age_adjustment_start).clip(lower=0)
    )
    date = pd.to_datetime(x[DATE], errors="coerce").dt
    margin = financial_margin(x, date.month, config)
    width = config.transition_width
    transition = (ndtr(-margin / width) + ndtr(-(margin + adjustment) / width)) / 2
    near = np.exp(-0.5 * ((margin + adjustment / 2) / width) ** 2)

    lines = (x["NumberOfOpenCreditLines"] - config.open_credit_reference).clip(*config.local_lines_range)
    tenure = (x["JobTenure"] - config.tenure_reference).clip(*config.local_tenure_range)
    payments = (x["PaymentHistory"] - config.payment_reference).clip(*config.local_payments_range)
    assets = np.log1p(x["NetWorth"].clip(lower=0) / 50_000).clip(upper=config.local_asset_cap)

    levels["transition"] = transition
    levels["transition_points"] = transition * points
    levels["early_shift"] = near * (date.year < config.early_year)
    levels["adjustment"] = near * adjustment
    levels["width"] = near * margin
    levels["local_lines"] = near * lines
    levels["local_tenure"] = near * tenure
    levels["local_payments"] = near * payments
    levels["local_repayment"] = near * lines * payments
    levels["local_capital"] = near * tenure * assets
    return levels


class FeatureEngineer:
    def __init__(self, config=FeatureConfig()):
        self.config = config

    def fit(self, frame, y=None):
        numeric = frame.select_dtypes("number").replace([np.inf, -np.inf], np.nan)
        self.medians = numeric.median().fillna(0)
        self.donors = None

        cfg = self.config
        fields = list(cfg.base_rate_fields)
        need = [*fields, "InterestRate", "BaseInterestRate", "TotalAssets", "TotalLiabilities", "NetWorth", "BankruptcyHistory"]
        complete = frame.dropna(subset=need)
        complete = complete[(complete["BaseInterestRate"] > 0) & (complete["InterestRate"] > 0)]
        if len(complete) < cfg.min_donor_rows:
            return self

        rate_model = LinearRegressionCustom().fit(complete[fields], complete["BaseInterestRate"])
        if abs(rate_model.coef_[0]) <= cfg.min_rate_slope:
            return self
        self.base_rate = (rate_model.intercept_, *rate_model.coef_)

        ordered = complete.sort_values("TotalAssets")
        quantiles = (np.arange(cfg.donor_count) + 0.5) / cfg.donor_count
        donors = ordered.iloc[(quantiles * len(ordered)).astype(int)]
        small_eq = complete.loc[complete["TotalAssets"] - complete["TotalLiabilities"] <= cfg.equity_floor, "NetWorth"]
        self.donors = pd.DataFrame({
            "other_assets": (donors["TotalAssets"] - donors["SavingsAccountBalance"]).clip(lower=0),
            "BankruptcyHistory": donors["BankruptcyHistory"],
            "low_equity": np.quantile(small_eq, quantiles) if len(small_eq) else cfg.equity_floor,
        })

        self.rate_spread = max(float((complete["InterestRate"] / complete["BaseInterestRate"]).std()), cfg.min_rate_spread)
        self.income_cuts = np.unique(np.quantile(complete["MonthlyIncome"], np.arange(1, cfg.income_bins) / cfg.income_bins))
        income_group = np.searchsorted(self.income_cuts, complete["MonthlyIncome"])
        self.credit_scores = np.arange(cfg.credit_min, cfg.credit_max + 1)
        self.credit_quantiles = np.random.default_rng(cfg.donor_seed).permutation(quantiles)
        credit_idx = complete["CreditScore"].astype(int).clip(cfg.credit_min, cfg.credit_max) - cfg.credit_min
        self.credit_counts = np.ones((len(self.income_cuts) + 1, len(self.credit_scores)))
        np.add.at(self.credit_counts, (income_group, credit_idx), 1)
        return self

    def transform(self, frame):
        x = frame.replace([np.inf, -np.inf], np.nan)
        missing_credit = x["CreditScore"].isna()
        missing_loan = x["LoanAmount"].isna()

        if missing_loan.any():
            loans = x.loc[missing_loan]
            r = loans["InterestRate"] / 12
            t = loans["LoanDuration"]
            factor = np.where(r == 0, t, (1 - (1 + r) ** (-t)) / np.where(r == 0, 1, r))
            x.loc[missing_loan, "LoanAmount"] = loans["MonthlyLoanPayment"] * factor

        if missing_credit.any() and self.donors is None:
            implied = self.config.credit_max - 2000 * (
                x["InterestRate"] - self.config.fallback_rate_offset - x["LoanDuration"] / 1200 - x["LoanAmount"] / 1e6
            )
            x["CreditScore"] = x["CreditScore"].fillna(implied.clip(self.config.credit_min, self.config.credit_max))

        filled = x.fillna(self.medians)
        basis = score_basis(filled, self.config)
        if missing_credit.any() and self.donors is not None:
            basis = basis.astype(float)
            basis.loc[missing_credit] = self._average_scenarios(filled.loc[missing_credit], frame.loc[missing_credit])
        basis["missing_credit"] = missing_credit.astype(float)
        return basis

    def fit_transform(self, frame, y=None):
        return self.fit(frame, y).transform(frame)

    def _average_scenarios(self, incomplete, original):
        size = len(self.donors)
        rows = np.repeat(np.arange(len(incomplete)), size)
        sim = incomplete.iloc[rows].copy()
        obs = original[["TotalAssets", "BankruptcyHistory", "NetWorth"]].notna().iloc[rows]
        donors = self.donors.iloc[np.tile(np.arange(size), len(incomplete))]

        sim["CreditScore"] = self._credit_scenarios(incomplete).ravel()
        assets = donors["other_assets"].to_numpy() + sim["SavingsAccountBalance"].to_numpy()
        sim["TotalAssets"] = sim["TotalAssets"].where(obs["TotalAssets"], assets)
        sim["BankruptcyHistory"] = sim["BankruptcyHistory"].where(obs["BankruptcyHistory"], donors["BankruptcyHistory"].to_numpy())
        equity = sim["TotalAssets"] - sim["TotalLiabilities"]
        net = np.where(equity > self.config.equity_floor, equity, donors["low_equity"])
        sim["NetWorth"] = sim["NetWorth"].where(obs["NetWorth"], net)
        return score_basis(sim, self.config).to_numpy().reshape(len(incomplete), size, -1).mean(axis=1)

    def _credit_scenarios(self, x):
        intercept, credit, amount, duration = self.base_rate
        offset = intercept + amount * x["LoanAmount"] + duration * x["LoanDuration"]
        base = offset.to_numpy()[:, None] + credit * self.credit_scores
        ratio = x["InterestRate"].to_numpy()[:, None] / base
        prior = self.credit_counts[np.searchsorted(self.income_cuts, x["MonthlyIncome"])]
        likelihood = np.exp(-0.5 * ((ratio - 1) / self.rate_spread) ** 2) / base

        low, high = self.config.quoted_rate_bounds
        tol = self.config.rate_tolerance
        admissible = (ratio >= low - tol) & (ratio <= high + tol)
        at_limit = np.isclose(ratio, low, atol=tol, rtol=0) | np.isclose(ratio, high, atol=tol, rtol=0)
        support = np.where(at_limit.any(axis=1, keepdims=True), at_limit, admissible)

        posterior = prior * likelihood * support
        posterior = np.where(posterior.sum(axis=1, keepdims=True) > 0, posterior, prior)
        cumulative = posterior.cumsum(axis=1)
        indices = [np.searchsorted(row, self.credit_quantiles * row[-1]) for row in cumulative]
        return self.credit_scores[np.stack(indices)]


def scale_risk_features(columns, scaler, local_penalty):
    matrix = scaler.transform(columns)
    matrix[:, columns.columns.str.startswith("local_")] /= np.sqrt(local_penalty)
    return matrix


def training_weights(columns, config):
    t = columns["transition"].to_numpy()
    var = (
        config.variance_floor
        + config.transition_variance * t * (1 - t)
        + config.missing_credit_variance * columns["missing_credit"].to_numpy()
    )
    w = 1 / var
    return w / w.mean()

# import numpy as np
# import pandas as pd
# from scipy.special import ndtr
# from sklearn.base import BaseEstimator, TransformerMixin
#
# from .config import DATE, FeatureConfig
# from .models import LinearRegressionCustom
# from .preprocessing import ZScoreScaler
#
#
# def financial_margin(x: pd.DataFrame, month: pd.Series, config: FeatureConfig) -> pd.Series:
#     education = x.EducationLevel.map(dict(config.education_weights)).fillna(0)
#     affordability = (
#         (x.CreditScore - config.credit_reference) / 250
#         - 12 * x.MonthlyIncome / config.annual_income_reference
#         + 2 * (x.TotalDebtToIncomeRatio - config.debt_ratio_reference)
#         + (x.LoanAmount - config.loan_reference) / 90_000
#         + 10 * (x.InterestRate - config.rate_reference)
#     )
#     history = (
#         .5 * x.BankruptcyHistory + .3 * x.PreviousLoanDefaults
#         - x.PaymentHistory / 120 - x.LengthOfCreditHistory / 60
#     )
#     household = (
#         .2 * x.EmploymentStatus.eq("Unemployed") - .1 * x.HomeOwnershipStatus.isin(["Own", "Mortgage"])
#         - (x.TotalAssets - x.TotalLiabilities).clip(lower=config.equity_floor) / 500_000
#         + (x.Age - config.age_reference).abs() / 100 - x.Experience / 200
#         + education - .1 * month.between(*config.warm_months)
#     )
#     return affordability + history + household
#
#
# def score_basis(
#     x: pd.DataFrame, config: FeatureConfig = FeatureConfig(),
# ) -> pd.DataFrame:
#     levels = pd.DataFrame(
#         {column: np.searchsorted(cuts, x[column], side="right") for column, cuts in config.bands},
#         index=x.index,
#     ).assign(
#         bankruptcy=x.BankruptcyHistory,
#         default=x.PreviousLoanDefaults,
#         employed=x.EmploymentStatus.eq("Employed").astype(float),
#     )
#     adjustment = (
#         .1 * (x.SavingsAccountBalance / 10_000).clip(upper=config.savings_adjustment_cap)
#         - .45 * (x.CreditCardUtilizationRate - config.utilization_reference)
#         + .009 * (x.Age - config.age_adjustment_start).clip(lower=0)
#     )
#     date = pd.to_datetime(x[DATE], errors="coerce").dt
#     margin = financial_margin(x, date.month, config)
#     width = config.transition_width
#     transition = (ndtr(-margin / width) + ndtr(-(margin + adjustment) / width)) / 2
#     # Constrain interactions to the reference score direction to reduce variance.
#     points = levels.to_numpy() @ np.asarray(config.band_weights)
#     near = np.exp(-.5 * ((margin + adjustment / 2) / width) ** 2)
#     lines = (x.NumberOfOpenCreditLines - config.open_credit_reference).clip(*config.local_lines_range)
#     tenure = (x.JobTenure - config.tenure_reference).clip(*config.local_tenure_range)
#     payments = (x.PaymentHistory - config.payment_reference).clip(*config.local_payments_range)
#     assets = np.log1p(x.NetWorth.clip(lower=0) / 50_000).clip(upper=config.local_asset_cap)
#     return levels.assign(
#         transition=transition,
#         transition_points=transition * points,
#         early_shift=near * date.year.lt(config.early_year),
#         adjustment=near * adjustment,
#         width=near * margin,
#         local_lines=near * lines,
#         local_tenure=near * tenure,
#         local_payments=near * payments,
#         local_repayment=near * lines * payments,
#         local_capital=near * tenure * assets,
#     )
#
#
# class FeatureEngineer(TransformerMixin, BaseEstimator):
#     def __init__(self, config: FeatureConfig = FeatureConfig()) -> None:
#         self.config = config
#
#     def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
#         x = frame.replace([np.inf, -np.inf], np.nan)
#         missing_credit = x.CreditScore.isna()
#         missing_loan = x.LoanAmount.isna()
#         if missing_loan.any():
#             loans = x.loc[missing_loan]
#             monthly_rate = loans.InterestRate / 12
#             term = loans.LoanDuration
#             annuity_factor = -np.expm1(-term * np.log1p(monthly_rate)) / monthly_rate.replace(0, np.nan)
#             principal = loans.MonthlyLoanPayment * annuity_factor.where(monthly_rate.ne(0), term)
#             x.loc[missing_loan, "LoanAmount"] = principal
#
#         if missing_credit.any() and self.donors is None:
#             implied = self.config.credit_max - 2000 * (
#                 x.InterestRate - self.config.fallback_rate_offset
#                 - x.LoanDuration / 1200 - x.LoanAmount / 1e6
#             )
#             x["CreditScore"] = x.CreditScore.fillna(implied.clip(self.config.credit_min, self.config.credit_max))
#
#         filled = x.fillna(self.medians)
#         basis = score_basis(filled, self.config)
#         if missing_credit.any() and self.donors is not None:
#             basis = basis.astype(float)
#             basis.loc[missing_credit] = self._average_scenarios(
#                 filled.loc[missing_credit], frame.loc[missing_credit]
#             )
#         return basis.assign(missing_credit=missing_credit.astype(float))
#
#     def _average_scenarios(self, incomplete, original):
#         size = len(self.donors)
#         rows = np.repeat(np.arange(len(incomplete)), size)
#         simulated = incomplete.iloc[rows].copy()
#         observed = original[["TotalAssets", "BankruptcyHistory", "NetWorth"]].notna().iloc[rows]
#         donors = self.donors.iloc[np.tile(np.arange(size), len(incomplete))]
#         simulated["CreditScore"] = self._credit_scenarios(incomplete).ravel()
#         assets = donors.other_assets.to_numpy() + simulated.SavingsAccountBalance.to_numpy()
#         simulated["TotalAssets"] = simulated.TotalAssets.where(observed.TotalAssets, assets)
#         simulated["BankruptcyHistory"] = simulated.BankruptcyHistory.where(
#             observed.BankruptcyHistory, donors.BankruptcyHistory.to_numpy()
#         )
#         equity = simulated.TotalAssets - simulated.TotalLiabilities
#         net = np.where(equity > self.config.equity_floor, equity, donors["low_equity"])
#         simulated["NetWorth"] = simulated.NetWorth.where(observed.NetWorth, net)
#         draws = score_basis(simulated, self.config).to_numpy()
#         return draws.reshape(len(incomplete), size, -1).mean(axis=1)
#
#     def _credit_scenarios(self, x):
#         intercept, credit, amount, duration = self.base_rate
#         offset = intercept + amount * x.LoanAmount + duration * x.LoanDuration
#         base = offset.to_numpy()[:, None] + credit * self.credit_scores
#         ratio = x.InterestRate.to_numpy()[:, None] / base
#         prior = self.credit_counts[np.searchsorted(self.income_cuts, x.MonthlyIncome)]
#         likelihood = np.exp(-.5 * ((ratio - 1) / self.rate_spread) ** 2) / base
#         low, high = self.config.quoted_rate_bounds
#         tol = self.config.rate_tolerance
#         admissible = (ratio >= low - tol) & (ratio <= high + tol)
#         at_limit = np.isclose(ratio, low, atol=tol, rtol=0) | np.isclose(ratio, high, atol=tol, rtol=0)
#         support = np.where(at_limit.any(axis=1, keepdims=True), at_limit, admissible)
#         posterior = prior * likelihood * support
#         posterior = np.where(posterior.sum(axis=1, keepdims=True) > 0, posterior, prior)
#         cumulative = posterior.cumsum(axis=1)
#         indices = [np.searchsorted(row, self.credit_quantiles * row[-1]) for row in cumulative]
#         return self.credit_scores[np.stack(indices)]
#
#     def fit(self, frame: pd.DataFrame, y=None) -> "FeatureEngineer":
#         numeric = frame.select_dtypes("number").replace([np.inf, -np.inf], np.nan)
#         self.medians = numeric.median().fillna(0)
#         self.donors = None
#
#         config = self.config
#         fields = list(config.base_rate_fields)
#         complete = frame.dropna(subset=[
#             *fields, "InterestRate", "BaseInterestRate", "TotalAssets",
#             "TotalLiabilities", "NetWorth", "BankruptcyHistory",
#         ])
#         complete = complete.loc[complete.BaseInterestRate.gt(0) & complete.InterestRate.gt(0)]
#         if len(complete) < config.min_donor_rows:
#             return self
#         rate_model = LinearRegressionCustom().fit(complete[fields], complete.BaseInterestRate)
#         if abs(rate_model.coef_[0]) <= config.min_rate_slope:
#             return self
#         self.base_rate = rate_model.intercept_, *rate_model.coef_
#
#         ordered = complete.sort_values("TotalAssets")
#         quantiles = (np.arange(config.donor_count) + .5) / config.donor_count
#         donors = ordered.iloc[(quantiles * len(ordered)).astype(int)]
#         small_equity = complete.loc[
#             complete.TotalAssets - complete.TotalLiabilities <= config.equity_floor, "NetWorth"
#         ]
#         self.donors = pd.DataFrame({
#             "other_assets": (donors.TotalAssets - donors.SavingsAccountBalance).clip(lower=0),
#             "BankruptcyHistory": donors.BankruptcyHistory,
#             "low_equity": np.quantile(small_equity, quantiles) if len(small_equity) else config.equity_floor,
#         })
#         self.rate_spread = max(float((complete.InterestRate / complete.BaseInterestRate).std()), config.min_rate_spread)
#         income_quantiles = np.arange(1, config.income_bins) / config.income_bins
#         self.income_cuts = np.unique(np.quantile(complete.MonthlyIncome, income_quantiles))
#         income_group = np.searchsorted(self.income_cuts, complete.MonthlyIncome)
#         self.credit_scores = np.arange(config.credit_min, config.credit_max + 1)
#         self.credit_quantiles = np.random.default_rng(config.donor_seed).permutation(quantiles)
#         credit_index = complete.CreditScore.astype(int).clip(config.credit_min, config.credit_max) - config.credit_min
#         self.credit_counts = np.ones((len(self.income_cuts) + 1, self.credit_scores.size))
#         np.add.at(self.credit_counts, (income_group, credit_index), 1)
#         return self
#
#
# def scale_risk_features(columns: pd.DataFrame, scaler: ZScoreScaler, local_penalty: float) -> np.ndarray:
#     """Standardize features and impose stronger Ridge shrinkage on local terms."""
#     matrix = scaler.transform(columns)
#     matrix[:, columns.columns.str.startswith("local_")] /= np.sqrt(local_penalty)
#     return matrix
#
#
# def training_weights(columns: pd.DataFrame, config: FeatureConfig) -> np.ndarray:
#     """Give less weight to uncertain transitions and incomplete profiles."""
#     transition = columns.transition.to_numpy()
#     variance = (
#         config.variance_floor + config.transition_variance * transition * (1 - transition)
#         + config.missing_credit_variance * columns.missing_credit.to_numpy()
#     )
#     weights = 1 / variance
#     return weights / weights.mean()
