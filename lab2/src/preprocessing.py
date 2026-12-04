import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder


TARGET = "LoanApproved"
CATEGORICAL = [
    "MaritalStatus", "HomeOwnershipStatus", "LoanPurpose", "EmploymentStatus", "EducationLevel",
]


def prepare_train(raw: pd.DataFrame) -> pd.DataFrame:
    """Удаляет строки без бинарной метки и точные дубликаты до разбиения."""
    train = raw.loc[raw[TARGET].isin([0, 1])].drop_duplicates().reset_index(drop=True)
    return train.astype({TARGET: int})


def loan_features(X: pd.DataFrame) -> pd.DataFrame:
    """Восстанавливает расчётные поля и строит признаки платёжеспособности."""
    frame = X.drop(columns=["ID", "ApplicationDate"], errors="ignore")
    month = pd.to_datetime(X["ApplicationDate"], errors="coerce").dt.month
    angle = 2 * np.pi * (month - 1) / 12
    frame["MonthSin"] = np.sin(angle)
    frame["MonthCos"] = np.cos(angle)

    rate = frame["InterestRate"] / 12
    # Обратная формула аннуитета, включая предел при нулевой ставке.
    factor = -np.expm1(-frame["LoanDuration"] * np.log1p(rate)) / rate.where(rate != 0)
    factor = factor.mask(rate == 0, frame["LoanDuration"])
    principal = frame["MonthlyLoanPayment"] * factor
    frame["LoanAmount"] = frame["LoanAmount"].fillna(principal.round())
    total_payment = frame["TotalDebtToIncomeRatio"] * frame["MonthlyIncome"]
    frame["MonthlyDebtPayments"] = frame["MonthlyDebtPayments"].fillna(
        (total_payment - frame["MonthlyLoanPayment"]).clip(lower=0),
    )
    frame["IncomeAfterPayments"] = frame["MonthlyIncome"] - total_payment
    frame["LoanToAnnualIncome"] = frame["LoanAmount"] / frame["AnnualIncome"].where(frame["AnnualIncome"] > 0)
    frame["LiquidSavingsToLoan"] = frame["SavingsAccountBalance"] / frame["LoanAmount"].where(frame["LoanAmount"] > 0)
    return frame.replace([np.inf, -np.inf], np.nan)


def native_categories(X: pd.DataFrame) -> pd.DataFrame:
    """Готовит строковые категории для CatBoost, оставляя числовые NaN."""
    frame = X.copy()
    frame[CATEGORICAL] = frame[CATEGORICAL].astype("string").fillna("__missing__").astype(str)
    return frame


def make_preprocessing(*, native=False) -> Pipeline:
    if native:
        encoding = FunctionTransformer(native_categories)
    else:
        encoding = ColumnTransformer([
            ("numeric", SimpleImputer(strategy="median", add_indicator=True), make_column_selector(dtype_include="number")),
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ]).set_output(transform="pandas")
    return Pipeline([
        ("features", FunctionTransformer(loan_features)),
        ("encoding", encoding),
    ])


def make_pipeline(estimator, *, native=False) -> Pipeline:
    return Pipeline([("preprocessing", make_preprocessing(native=native)), ("model", estimator)])
