"""Модели бинарной классификации для лабораторной работы № 2."""

from .bagging import BaggingClassifier
from .boosting import GradientBoostingClassifier

__all__ = ["BaggingClassifier", "GradientBoostingClassifier"]
