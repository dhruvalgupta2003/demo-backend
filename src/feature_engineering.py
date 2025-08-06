from abc import ABC, abstractmethod
from typing import Dict, List, Any, Union, Callable
import pandas as pd
import numpy as np
from loguru import logger

# Abstract Base Class for Feature Engineering Strategy
# ----------------------------------------------------
class FeatureEngineeringStrategy(ABC):
    """
    Abstract base class defining the interface for feature engineering strategies.
    
    This class defines the contract that all concrete feature engineering strategy
    implementations must follow.
    """
    
    @abstractmethod
    def add_feature(self, feature_name: str, formula: Union[Callable[[pd.DataFrame], pd.Series], Callable[[pd.Series], Any]], description: str = "", row_wise: bool = False) -> None:
        """
        Add a new feature creation formula to the strategy.
        
        Args:
            feature_name (str): Name of the feature to be created
            formula (Union[Callable[[pd.DataFrame], pd.Series], Callable[[pd.Series], Any]]): Function that creates the feature
            description (str, optional): Description of the feature. Defaults to ""
            row_wise (bool):  Whether the formula should be applied row-wise. Defaults to False.
        """
        pass
    
    @abstractmethod
    def create_feature(self, df: pd.DataFrame, features_to_create: List[str] = None) -> pd.DataFrame:
        """
        Create specified features or all registered features.
        
        Args:
            df (pd.DataFrame): Input DataFrame to create features from
            features_to_create (List[str], optional): List of feature names to create. 
                If None, creates all registered features. Defaults to None.
        
        Returns:
            pd.DataFrame: DataFrame with new features added
        """
        pass
    
    @abstractmethod
    def encode_categorical(self, df: pd.DataFrame, column: str, mapping: Dict[Any, int] = None, 
                         handle_unknown: str = 'error') -> pd.DataFrame:
        """
        Encode a categorical column using provided mapping or create a new mapping.
        
        Args:
            df (pd.DataFrame): Input DataFrame
            column (str): Name of the categorical column to encode
            mapping (Dict[Any, int], optional): Dictionary mapping categories to integers.
                If None, creates a new mapping. Defaults to None.
            handle_unknown (str, optional): Strategy for handling unknown values.
                Options are 'error' or 'ignore'. Defaults to 'error'.
        
        Returns:
            pd.DataFrame: DataFrame with encoded categorical column
        """
        pass
    
    @abstractmethod
    def get_feature_descriptions(self) -> Dict[str, str]:
        """
        Get descriptions of all registered features.
        
        Returns:
            Dict[str, str]: Dictionary mapping feature names to their descriptions
        """
        pass

# Concrete Strategy Class for Custom Feature Creation
# ----------------------------------------------------
class FeatureCreatorStrategy(FeatureEngineeringStrategy):
    def __init__(self):
        self.features = {}
        self.categorical_mappings = {}
    # Modify the feature addition for row-wise functions
    def add_feature(self, feature_name: str, formula: Union[Callable[[pd.DataFrame], pd.Series], Callable[[pd.Series], Any]], description: str = "", row_wise: bool = False) -> None:
        """Add a new feature creation formula."""
        self.features[feature_name] = {
            'formula': formula,
            'description': description,
            'row_wise': row_wise
        }

    # Modify the `create_feature` method in `FeatureCreatorStrategy` to handle row-wise features
    def create_feature(self, df: pd.DataFrame, features_to_create: List[str] = None) -> pd.DataFrame:
        """Create specified features or all registered features."""
        result_df = df.copy()

        # Determine which features to create
        if features_to_create is None:
            features_to_create = list(self.features)

        # Create each feature
        for feature_name in features_to_create:
            if feature_name not in self.features:
                raise ValueError(f"Feature '{feature_name}' not found in registered features")

            try:
                # Log the formula being used
                logger.debug(f"Applying formula for feature '{feature_name}'")

                # Create the feature
                if self.features[feature_name]['row_wise']:
                    result_df[feature_name] = df.apply(self.features[feature_name]['formula'], axis=1)
                else:
                    result_df[feature_name] = self.features[feature_name]['formula'](result_df)
                    
                logger.info(f"Feature '{feature_name}' created successfully")
            except KeyError as e:
                logger.error(f"Missing column in DataFrame: {str(e)}")
                raise KeyError(f"Missing required column: {str(e)}")
            except Exception as e:
                logger.error(f"Error creating feature '{feature_name}': {str(e)}")
                raise
        return result_df

    def encode_categorical(self, df: pd.DataFrame, column: str, mapping: Dict[Any, int] = None, handle_unknown: str = 'error') -> pd.DataFrame:
        """Encode a categorical column using provided mapping or create a new mapping."""
        result_df = df.copy()

        if mapping is None:
            unique_values = df[column].unique()
            mapping = {val: idx for idx, val in enumerate(unique_values)}

        self.categorical_mappings[column] = mapping

        if handle_unknown == 'ignore':
            result_df[column] = df[column].map(lambda x: mapping.get(x, -1))
        else:
            result_df[column] = df[column].map(mapping)

        return result_df

    def get_feature_descriptions(self) -> Dict[str, str]:
        """Get descriptions of all registered features."""
        return {name: info['description'] for name, info in self.features.items()}

# Context Class for Feature Engineering
# -------------------------------------
class FeatureEngineeringContext:
    def __init__(self, strategy: FeatureEngineeringStrategy = None):
        self._strategy = strategy or FeatureCreatorStrategy()

    def set_strategy(self, strategy: FeatureEngineeringStrategy):
        """Set a different feature engineering strategy."""
        self._strategy = strategy
        logger.info(f"Strategy set to {strategy.__class__.__name__}.")
    
    def add_new_features(self, feature_name:str, formula: Union[Callable[[pd.DataFrame], pd.Series], Callable[[pd.Series], Any]], description: str, row_wise: bool = False):
        """Add a new feature to the strategy."""
        self._strategy.add_feature(feature_name, formula, description, row_wise)
        logger.info(f"Feature '{feature_name}' added successfully.")

    def apply_feature_creation(self, df: pd.DataFrame, features_to_create: List[str] = None) -> pd.DataFrame:
        """Apply the current strategy to create features."""
        return self._strategy.create_feature(df, features_to_create)

    def apply_categorical_encoding(self, df: pd.DataFrame, column: str, mapping: Dict[Any, int] = None, handle_unknown: str = 'error') -> pd.DataFrame:
        """Apply categorical encoding using the current strategy."""
        return self._strategy.encode_categorical(df, column, mapping, handle_unknown)

# Usage Example
if __name__ == "__main__":
    # Create feature engineering context with default strategy
    # feature_creator = FeatureEngineeringContext()
    
    # # # Load data
    # df = pd.read_csv('../data/raw/business_loan_application_data_20241105_142336.csv')
    
    # # # Define features to create
    # # # features = ['TurnoverRatio']
    
    # # # Add TurnoverRatio feature
    # feature_creator.add_new_features(
    #     'TurnoverRatio',
    #     lambda df: df['AnnualTurnover'] / df['LoanAmount'],
    #     "Ratio of annual turnover to loan amount"
    # )
    # transformed_df = feature_creator.apply_feature_creation(df)
    
    # feature_creator.add_new_features(
    #     'ProfitRatio',
    #     lambda df: df['NetProfit'] / df['LoanAmount'],
    #     "Ratio of net profit to loan amount"
    # )
    # transformed_df = feature_creator.apply_feature_creation(transformed_df)
    
    # def assess_risk_score(row):
    #     risk_score = 0

    #     # Financial health (0-25 points)
    #     if row['NetProfit'] < 0:
    #         risk_score += 25
    #     elif row['NetProfit'] / row['AnnualTurnover'] < 0.05:
    #         risk_score += 15
    #     elif row['NetProfit'] / row['AnnualTurnover'] < 0.10:
    #         risk_score += 5

    #     # Credit history (0-15 points)
    #     if row['PreviousLoanDefaults'] > 1:
    #         risk_score += 15
    #     elif row['PreviousLoanDefaults'] == 1:
    #         risk_score += 10

    #     # Company stability (0-10 points)
    #     if row['YearsInBusiness'] < 2:
    #         risk_score += 10
    #     elif row['YearsInBusiness'] < 5:
    #         risk_score += 5

    #     # Loan specifics (0-20 points)
    #     loan_to_turnover_ratio = row['LoanAmount'] / row['AnnualTurnover']
    #     if loan_to_turnover_ratio > 0.5:
    #         risk_score += 20
    #     elif loan_to_turnover_ratio > 0.3:
    #         risk_score += 10
    #     elif loan_to_turnover_ratio > 0.1:
    #         risk_score += 5

    #     # Turnover ratio (0-15 points)
    #     if row['TurnoverRatio'] < 0.5:
    #         risk_score += 15
    #     elif row['TurnoverRatio'] < 1:
    #         risk_score += 10
    #     elif row['TurnoverRatio'] < 1.5:
    #         risk_score += 5

    #     # Profit ratio (0-15 points)
    #     if row['ProfitRatio'] < 0.1:
    #         risk_score += 15
    #     elif row['ProfitRatio'] < 0.2:
    #         risk_score += 10
    #     elif row['ProfitRatio'] < 0.3:
    #         risk_score += 5

    #     # Collateral (0-10 points)
    #     if row['CollateralOffered'] == 'No collateral':
    #         risk_score += 10

    #     return risk_score

    # # Apply the function row-wise
    # # df['RiskScore'] = df.apply(assess_risk_score, axis=1)

    # feature_creator.add_new_features(
    #     'RiskScore',
    #     assess_risk_score,
    #     "Composite risk score based on multiple factors",
    #     row_wise = True
    # )

    
    # # # Create features
    # transformed_df = feature_creator.apply_feature_creation(transformed_df)

    
    # try:
    #     # Encode categorical variables
    #     categorical_mappings = {
    #         'CompanyType': {
    #             'Public Limited Company': 0,
    #             'Private Limited Company': 1,
    #             'Partnership': 2,
    #             'Sole Proprietorship': 3
    #         },
    #         'CompanyAccountsStatus': {
    #             'Overdue': 0,
    #             'Up to date': 1
    #         },
    #     }
    #     for column, mapping in categorical_mappings.items():
    #         transformed_df = feature_creator.apply_categorical_encoding(
    #             transformed_df,
    #             column,
    #             mapping=mapping
    #         )
            
    # except Exception as e:
    #     logger.error(f"Error in Feature Engineering Step: {e}")
        
    # logger.info(transformed_df.info())
    # print(transformed_df['GuarantorDetails'].value_counts())
   pass