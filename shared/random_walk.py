"""One-day-ahead Gaussian random walk for the shared industry returns."""

import pandas as pd

from data_utils import load_french49


def forecast(table: str = "value") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the predictive mean and standard deviation in decimal return units.

    Both tables retain the loader's date index and industry columns. Cells
    with fewer than 126 valid returns in the prior 252 trading rows are missing.
    """
    returns = load_french49(table)
    sigma = returns.rolling(window=252, min_periods=126).std().shift(1)
    mean = (sigma * 0).where(sigma.notna())
    return mean, sigma
