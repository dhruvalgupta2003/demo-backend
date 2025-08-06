from abc import ABC, abstractmethod

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from loguru import logger

# Abstract Base class for Outlier Detection Strategy
class OutlierDetectionStrategy(ABC):
    @abstractmethod
    def detect_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Abstract method to detect outliers in the given DataFrame.

        Parameters:
        df (pd.DataFrame): The dataframe containing features for outlier Detection.

        returns:
        pd.DataFrame: A boolean dataframe indicating where outliers are located.
        """
        pass

# Concrete Strategy for Z-Score Based Outlier Detection
class ZScoreOutlierDetection(OutlierDetectionStrategy):
    def __init__(self, threshold=3):
        self.threshold = threshold
    
    def detect_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("Detecting outliers using the Z-score method.")
        z_scores = np.abs((df - df.mean()) / df.std())
        outliers = z_scores > self.threshold
        logger.info(f"Outliers detected with Z-score threshold: {self.threshold}")
        return outliers
    
# Concrete Strategy for IQR based Outlier Detection
class IQROutlierDetection(OutlierDetectionStrategy):
    def detect_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("Detecting Outliers using IQR method.")
        #  Create an empty DataFrame to store outlier results
        outlier_results = pd.DataFrame(False, index=df.index, columns=df.columns)

        # Iterate over each feature (column) to calculate IQR and detect outliers
        for column in df.columns:
            if pd.api.types.is_numeric_dtype(df[column]):  # Check if the column is numeric
                Q1 = df[column].quantile(0.25)
                Q3 = df[column].quantile(0.75)
                IQR = Q3 - Q1
                
                # Determine outliers for the current column
                outlier_mask = (df[column] < (Q1 - 1.5 * IQR)) | (df[column] > (Q3 + 1.5 * IQR))
                
                # Store results in the outlier_results DataFrame
                outlier_results[column] = outlier_mask
        
        logger.info("Outliers detected using the IQR method.")
        
        return outlier_results

# Context Class for Outlier Detection and Handling
class OutlierDetector:
    def __init__(self, strategy: OutlierDetectionStrategy):
        self.strategy = strategy
    
    def set_strategy(self, strategy: OutlierDetectionStrategy):
        logger.info("Switching Outlier detection strategy")
        self.strategy = strategy

    def detect_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("Executing outlier detection strategy.")
        return self.strategy.detect_outliers(df)
    
    def handle_outliers(self, df: pd.DataFrame, method="remove", **kwargs) -> pd.DataFrame:
        outliers = self.strategy.detect_outliers(df)

        if method == "remove":
            logger.info("Removing outliers from the dataset.")
            df_cleaned = df[(~outliers).all(axis=1)]
        elif method == "cap":
            logger.info("Capping outliers in the dataset")
            # Initialize a copy of the DataFrame to avoid modifying the original
            df_cleaned = df.copy()
            
            # Clip outliers for each column individually
            for column in df.columns:
                if pd.api.types.is_numeric_dtype(df[column]):  # Check if the column is numeric
                    lower_bound = df[column].quantile(0.01)
                    upper_bound = df[column].quantile(0.99)
                    # Clip values outside of the bounds
                    df_cleaned[column] = df[column].clip(lower=lower_bound, upper=upper_bound)
        else:
            logger.warning(f"Unknown method '{method}'. No outlier handling performed. ")
            return df

        logger.info("Oulier handling completed.")
        return df_cleaned

    def visualize_outliers(self, df: pd.DataFrame, features: list ):
        logger.info(f"Visualizing outliers for features: {features}")

        for feature in features:
            plt.figure(figsize=(10,6))
            sns.boxenplot(x=df[features])
            plt.title(f"Boxplot of {feature}")
            plt.show()
        
        logger.info("Outlier Visualization Completed")


