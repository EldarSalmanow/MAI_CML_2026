from pathlib import Path

import pandas as pd

from .preprocessing import TARGET


def make_submission(model, test: pd.DataFrame, example: pd.DataFrame, output_path: Path) -> pd.DataFrame:
    """Сохраняет вероятности одобрения в порядке ID из примера Kaggle."""
    probabilities = model.predict_proba(test)[:, 1]
    submission = pd.DataFrame({"ID": test["ID"], TARGET: probabilities})
    submission = submission.set_index("ID").loc[example["ID"]].reset_index()
    submission.to_csv(output_path, index=False)
    return submission
