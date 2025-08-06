from abc import ABC, abstractmethod

import pandas as pd
import os
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from loguru import logger

# Abstract Base Class for Data Splitting Strategy
# -----------------------------------------------
# This class defines a common interface for different data splitting strategies.
# Subclasses must implement the split_data method.
class DataSplittingStrategy(ABC):
    @abstractmethod
    def split_data(self, df: pd.DataFrame, target_column: str):
        """
        Abstract method to split the data into training and testing sets.

        Parameters:
        df (pd.DataFrame): The input DataFrame to be split.
        target_column (str): The name of the target column.

        Returns:
        X_train, X_test, y_train, y_test: The training and testing splits for features and target.
        """
        pass

# Concrete Strategy for Simple Train-Test Split
# ---------------------------------------------
# This strategy implements a simple train-test split.
class SimpleTrainTestSplitStrategy(DataSplittingStrategy):
    def __init__(self, test_size=0.2, random_state=42):
        """
        Initializes the SimpleTrainTestSplitStrategy with specific parameters.

        Parameters:
        test_size (float): The proportion of the dataset to include in the test split.
        random_state (int): The seed used by the random number generator.
        """
        self.test_size = test_size
        self.random_state = random_state

    def split_data(self, df: pd.DataFrame, target_column: str):
        """
        Splits the data into training and testing sets using a simple train-test split.

        Parameters:
        df (pd.DataFrame): The input DataFrame to be split.
        target_column (str): The name of the target column.

        Returns:
        X_train, X_test, y_train, y_test: The training and testing splits for features and target.
        """
        logger.info("Performing simple train-test split.")

        if target_column not in df.columns:
            logger.error(f"Target column '{target_column}' not found in DataFrame.")
            raise ValueError(f"Target column '{target_column}' not found in DataFrame.")
        

        X = df.drop(columns=[target_column])
        y = df[target_column]

        # Create the "processed data folder" if it doesn't exist
        processed_data_folder = os.path.join('/home/innobit/Desktop/work/Loan_APP/Backend', 'data', 'processed')
        if not os.path.exists(processed_data_folder):
            os.makedirs(processed_data_folder)
        
        logger.info("Storing Testing data for model Inferencing.")
        # Save X_Test as a CSV file in the "testing data folder"
        processed_file_path = os.path.join(processed_data_folder, "processed_loan.csv")
        X.to_csv(processed_file_path, index=False)
        

        # SMOTE Technique to avoid oversampling
        # logger.info("Applying SMOTE technique to avoid oversampling.")
        # X,y = SMOTE().fit_resample(X,y)
        
        # If y is a pandas Series
        if hasattr(y, 'value_counts'):
            print(y.value_counts())

        # If y is a numpy array
        else:
            import numpy as np
            unique, counts = np.unique(y, return_counts=True)
            for value, count in zip(unique, counts):
                print(f"Class {value}: {count}")

        # Split the data into training and testing sets
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state
        )

        logger.info("Train-test split completed.")

        return X_train, X_test, y_train, y_test


# Context Class for Data Splitting
# --------------------------------
# This class uses a DataSplittingStrategy to split the data.
class DataSplitter:
    def __init__(self, strategy: DataSplittingStrategy):
        """
        Initializes the DataSplitter with a specific data splitting strategy.

        Parameters:
        strategy (DataSplittingStrategy): The strategy to be used for data splitting.
        """
        self._strategy = strategy

    def set_strategy(self, strategy: DataSplittingStrategy):
        """
        Sets a new strategy for the DataSplitter.

        Parameters:
        strategy (DataSplittingStrategy): The new strategy to be used for data splitting.
        """
        logger.info("Switching data splitting strategy.")
        self._strategy = strategy

    def split(self, df: pd.DataFrame, target_column: str):
        """
        Executes the data splitting using the current strategy.

        Parameters:
        df (pd.DataFrame): The input DataFrame to be split.
        target_column (str): The name of the target column.

        Returns:
        X_train, X_test, y_train, y_test: The training and testing splits for features and target.
        """
        logger.info("Splitting data using the selected strategy.")
        return self._strategy.split_data(df, target_column)