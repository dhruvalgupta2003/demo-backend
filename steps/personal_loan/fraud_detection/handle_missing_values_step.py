import pandas as pd
from src.handle_missing_values import (DropMissingValueStrategy, FillMissingValuesStrategy, MissingHandler)
from zenml import step

@step
def handle_missing_values_step(df: pd.DataFrame, strategy: str = "mode", fill_value: str = None) -> pd.DataFrame:
    """Handles missing values using MissingValueHandler and the specified strategy."""

    if strategy == "drop":
        handler = MissingHandler(DropMissingValueStrategy(axis=0))
    elif strategy in ["mean", "mode", "median", "constant"]:
        handler = MissingHandler(FillMissingValuesStrategy(method=strategy))
    else:
        raise ValueError(f"Unsupported missing value handling strategy: {strategy}")
    
    cleaned_df = handler.handle_missing_values(df, fill_value)

    return cleaned_df