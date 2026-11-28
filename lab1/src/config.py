from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

SEED = 42
TARGET = "RiskScore"
ID = "ID"
DATE = "ApplicationDate"
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw"

Method = Literal["analytical", "gd", "sgd"]
Penalty = Literal["l1", "l2", "elasticnet", "lp"]
DEMO_COLUMNS = ("Age", "MonthlyIncome", "DebtToIncomeRatio", "LengthOfCreditHistory")
EDA_COLUMNS = ("CreditScore", "AnnualIncome", "MonthlyIncome", "InterestRate", "NetWorth")
EDA_PAIRS = (("CreditScore", TARGET), ("CreditScore", "MonthlyIncome"))


@dataclass(frozen=True)
class FeatureConfig:
    bands: tuple[tuple[str, tuple[float, ...]], ...] = (
        ("CreditScore", (600, 650, 700, 750)),
        ("AnnualIncome", (30_000, 50_000, 80_000, 120_000)),
        ("DebtToIncomeRatio", (.2, .3, .4, .5)),
        ("NetWorth", (50_000, 100_000, 250_000, 500_000)),
        ("LengthOfCreditHistory", (3, 5, 7, 10)),
        ("CreditCardUtilizationRate", (.2, .4, .6, .8)),
    )
    band_weights: tuple[float, ...] = (-4, -2, 2, -2, -1, 1.2, 12, 2.5, -3)
    education_weights: tuple[tuple[str, float], ...] = (
        ("High School", .2), ("Associate", .1), ("Bachelor", 0.),
        ("Master", -.1), ("Doctorate", -.2),
    )
    transition_width: float = .52
    early_year: int = 1985
    age_reference: float = 40.
    credit_reference: float = 600.
    annual_income_reference: float = 100_000.
    debt_ratio_reference: float = .4
    loan_reference: float = 10_000.
    rate_reference: float = .05
    age_adjustment_start: float = 50.
    utilization_reference: float = .3
    savings_adjustment_cap: float = 5.
    open_credit_reference: float = 3.
    tenure_reference: float = 5.
    payment_reference: float = 24.
    local_lines_range: tuple[float, float] = (-3., 4.)
    local_tenure_range: tuple[float, float] = (-4., 5.)
    local_payments_range: tuple[float, float] = (-8., 8.)
    local_asset_cap: float = 4.
    warm_months: tuple[int, int] = (3, 8)
    credit_min: int = 300
    credit_max: int = 850
    base_rate_fields: tuple[str, ...] = ("CreditScore", "LoanAmount", "LoanDuration")
    quoted_rate_bounds: tuple[float, float] = (.8, 1.2)
    rate_tolerance: float = 1e-9
    min_rate_slope: float = 1e-10
    min_rate_spread: float = .01
    equity_floor: float = 1000.
    fallback_rate_offset: float = .04
    donor_count: int = 96
    min_donor_rows: int = 64
    income_bins: int = 10
    donor_seed: int = SEED
    local_penalty: float = 1000.
    variance_floor: float = 6.25
    transition_variance: float = 300.
    missing_credit_variance: float = 25.


@dataclass(frozen=True)
class ProjectConfig:
    train_path: Path = DATA / "train.csv"
    test_path: Path = DATA / "test.csv"
    template_path: Path = DATA / "ex.csv"
    submission_path: Path = ROOT / "data" / "submissions" / "submission.csv"
    target_bounds: tuple[float, float] = (0., 100.)
    n_splits: int = 5
    seed: int = SEED
    ridge_alpha: float = 1.
    demo_train_size: int = 600
    demo_validation_size: int = 200
    loo_subset_size: int = 100
    features: FeatureConfig = field(default_factory=FeatureConfig)
