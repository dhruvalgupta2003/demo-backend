from typing import Tuple

import pandas as pd
import os
from src.data_splitter import DataSplitter, SimpleTrainTestSplitStrategy
from zenml import step
from loguru import logger

@step
def data_splitter_step(df: pd.DataFrame, target_column: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Splits the data into training and testing  setus using DataSplitter and a chosen strategy
    """
    splitter = DataSplitter(strategy=SimpleTrainTestSplitStrategy())
    
    # Taking only the fraud Data for classification
    fraud_mask = df['IsFraud'] == 1
    X_fraud = df[fraud_mask]
    
    X_Train, X_Test, y_train, y_test = splitter.split(X_fraud, target_column)
    print(X_Train.info())

    return X_Train, X_Test, y_train, y_test