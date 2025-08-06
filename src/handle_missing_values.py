from abc import ABC, abstractmethod
import pandas as pd
from loguru import logger

# Abstract Base Class For Missing Value Handling Strategy
class MissingValueHandlingStrategy(ABC):
    @abstractmethod
    def handle(self, df: pd.DataFrame, fill_value=None) -> pd.DataFrame:
        """
        Abstract method to handle missing values in the DataFrame.

        Parameters:
        df (pd.DataFrame): The input DataFrame containing missing values.

        Returns:
        pd.DataFrame: The DataFrame with missing values handled.
        """
        pass

# Concrete Strategy for Dropping Missing Values
class DropMissingValueStrategy(MissingValueHandlingStrategy):
    def __init__(self, axis=0, thresh=None):
        """
        Initializes the DropMissingValuesStrategy with specific parameters.

        Parameters:
        axis (int): 0 to drop rows with missing values, 1 to drop columns with missing values.
        thresh (int): The threshold for non-NA values. Rows/Columns with less than thresh non-NA values are dropped.
        """
        self.axis = axis
        self.thresh = thresh

    def handle(self, df: pd.DataFrame, fill_value=None) -> pd.DataFrame:
        """
        Drops rows or columns with missing values based on the axis and threshold.

        Parameters:
        df (pd.DataFrame): The input DataFrame containing missing values.

        Returns:
        pd.DataFrame: The DataFrame with missing values dropped.
        """
        logger.info(f"Dropping missing values with axis={self.axis} and thresh={self.thresh}")
        df_cleaned = df.dropna(axis=self.axis, thresh=self.thresh)
        logger.info("Missing values dropped.")
        return df_cleaned


# Concrete Strategy for Filling Missing Values
class FillMissingValuesStrategy(MissingValueHandlingStrategy):
    def __init__(self, method="mode", fill_value=None):
        """
        Initializes the FillMissingValuesStrategy with a specific method or fill value.

        Parameters:
        method (str): The method to fill missing values ('mean', 'median', 'mode', or 'constant').
        fill_value (any): The constant value to fill missing values when method='constant'.
        """
        self.method = method
        self.fill_value = fill_value

    def handle(self, df: pd.DataFrame, fill_value=None) -> pd.DataFrame:
        """
        Fills missing values using the specified method or constant value.

        Parameters:
        df (pd.DataFrame): The input DataFrame containing missing values.
        fill_value (any): Optional specific fill value for 'constant' method, overrides the initialized value.

        Returns:
        pd.DataFrame: The DataFrame with missing values filled.
        """
        logger.info(f"Filling missing values using method: {self.method}")

        # Use provided fill_value if method is 'constant' and a fill_value is given
        fill_value = fill_value if fill_value is not None else self.fill_value

        # Clean the unwanted column if it exists
        if "Unnamed: 0" in df.columns:
            df = df.drop("Unnamed: 0", axis=1)
            logger.info("cleaned Unnamed Column")

        df_cleaned = df.copy()
        if self.method == "mean":
            numeric_columns = df_cleaned.select_dtypes(include="number").columns
            df_cleaned[numeric_columns] = df_cleaned[numeric_columns].fillna(
                df[numeric_columns].mean()
            )
        elif self.method == "median":
            numeric_columns = df_cleaned.select_dtypes(include="number").columns
            df_cleaned[numeric_columns] = df_cleaned[numeric_columns].fillna(
                df[numeric_columns].median()
            )
        elif self.method == "mode":
            for column in df_cleaned.columns:
               df_cleaned[column] = df_cleaned[column].fillna(df[column].mode().iloc[0])
        elif self.method == "constant":
            df_cleaned = df_cleaned.fillna(fill_value)
        else:
            logger.warning(f"Unknown method '{self.method}'. No missing values handled.")

        logger.info("Missing values filled.")
        return df_cleaned


# Context Class for Handling Missing Values
class MissingHandler:
    def __init__(self, strategy: MissingValueHandlingStrategy):
        """
        Initializes the MissingValueHandler with a specific missing value handling strategy.

        Parameters:
        strategy (MissingValueHandlingStrategy): The strategy to be used for handling missing values.
        """
        self._strategy = strategy

    def set_strategy(self, strategy: MissingValueHandlingStrategy):
        """
        Sets a new strategy for the MissingValueHandler.

        Parameters:
        strategy (MissingValueHandlingStrategy): The new strategy to be used for handling missing values.
        """
        logger.info("Switching missing value handling strategy.")
        self._strategy = strategy

    def handle_missing_values(self, df: pd.DataFrame, fill_value=None) -> pd.DataFrame:
        """
        Executes the missing value handling using the current strategy.

        Parameters:
        df (pd.DataFrame): The input DataFrame containing missing values.
        fill_value (any): Optional specific fill value, passed to the strategy if applicable.

        Returns:
        pd.DataFrame: The DataFrame with missing values handled.
        """
        logger.info("Executing missing value handling strategy.")
        return self._strategy.handle(df, fill_value)


# Example usage:
if __name__ == "__main__":
    # Example dataframe
    # df = pd.read_csv('../data/raw/business_loan_application_data_20241105_142336.csv')

    # # # Initialize missing value handler with a specific strategy
    # missing_value_handler = MissingHandler(DropMissingValueStrategy(axis=0, thresh=3))
    # # # df_cleaned = missing_value_handler.handle_missing_values(df)

    # # # Switch to filling missing values with mode
    # missing_value_handler.set_strategy(FillMissingValuesStrategy(method='constant'))
    # df_filled = missing_value_handler.handle_missing_values(df, fill_value="N/A")

    # print(df_filled.info())
    pass