import pandas as pd
import numpy as np
from loguru import logger
from src.feature_engineering import ( FeatureCreatorStrategy, FeatureEngineeringContext, FeatureEngineeringStrategy)
from zenml import step

@step
def feature_engineering_step(df: pd.DataFrame ) -> pd.DataFrame:
    """Performs Feature engineering using FeatureEngineer and selected strategy"""

    # Ensure features is a list, even if not provided
    # if features is None:
    #     features = []
    columns_to_drop = ['LoanApproved']
    df = df.drop(columns=[col for col in columns_to_drop if col in df.columns])

    feature_creator = FeatureEngineeringContext()
    # engineer new features
    ## 1. SavingsToIncomeRatio
    feature_creator.add_new_features(
        'SavingsToIncomeRatio',
        lambda df: df['SavingsAccountBalance'] / df['AnnualIncome'],
        "Ratio of savings account balance to annual income"
    )
    # create new feature
    transformed_df = feature_creator.apply_feature_creation(df)
    
    ## 2. LoanToIncomeRatio
    feature_creator.add_new_features(
        'LoanToIncomeRatio',
        lambda df: df['LoanAmount'] / df['AnnualIncome'],
        "Ratio of loan amount to annual income"
    )
    transformed_df = feature_creator.apply_feature_creation(transformed_df)
    
    
    ## 3. MonthlyIncomeToDebtRatio
    feature_creator.add_new_features(
        'MonthlyIncomeToDebtRatio',
        lambda df: (df['AnnualIncome'] / 12) / df['MonthlyDebtPayments'],
        "Ratio of monthly income to debt"
    )
    
    # create new feature with transformed df
    transformed_df = feature_creator.apply_feature_creation(transformed_df)
    ## 4. RiskScore
    def calculate_risk_score(row):
        """
        Calculates the risk score based on credit and financial factors.

        Parameters:
        row (pd.Series): A row of data containing credit and financial information.

        Returns:
        float: Calculated risk score.
        """
        # Risk score based on various financial indicators, with higher values indicating higher risk

        risk_score = (
            (1 - row['CreditScore'] / 850) * 30 +  # Higher credit score means lower risk
            row['DebtToIncomeRatio'] * 20 +        # Higher debt-to-income ratio means higher risk
            (1 - row['PaymentHistory'] / 30) * 15 +  # Less payment history means higher risk
            row['CreditCardUtilizationRate'] * 15 +  # Higher utilization means higher risk
            min(1, 1 - row['SavingsToIncomeRatio']) * 10 +  # Lower savings ratio means higher risk
            row['BankruptcyHistory'] * 10  # Bankruptcy history presence means higher risk
        )

        return risk_score
    
    feature_creator.add_new_features(
        'RiskScore',
        calculate_risk_score,
        "Composite risk score based on multiple factors",
        row_wise=True
    )
    # create new feature with transformed df
    transformed_df = feature_creator.apply_feature_creation(transformed_df)
    
    ## 5. Creditworthiness
    def evaluate_creditworthiness(row):
        """
        Calculates the creditworthiness score based on various financial and personal factors.

        Parameters:
        row (pd.Series): A row of data containing financial and personal information.

        Returns:
        float: Calculated creditworthiness score.
        """
        
        # Credit score calculation based on various parameters
        creditworthiness_score = (
            (row['CreditScore'] / 850) * 25 +  # Higher credit score, higher creditworthiness
            min(1, 1 - (row['AnnualIncome'] / 200000)) * 20 +  # Higher income contributes positively up to a cap
            (1 - row['DebtToIncomeRatio']) * 15 +  # Lower debt-to-income ratio is better
            int((row['EmploymentStatus'] == 'Employed')) * 10 +  # Being employed adds to creditworthiness
            min(1, 1 - (row['LengthOfCreditHistory'] / 20)) * 10 +  # Longer credit history, up to 20 years, is better
            (1 - row['PreviousLoanDefaults']) * 10 +  # Fewer defaults are better
            min(1, 1 - (row['SavingsAccountBalance'] / 50000))* 10  # Savings balance up to 50,000 adds points
        )

        # Ensure the score is within a 0-100 range
        return max(0, min(creditworthiness_score, 100))

    
    feature_creator.add_new_features(
        'Creditworthiness',
        evaluate_creditworthiness,
        "Composite creditworthiness score based on multiple factors",
        row_wise=True
    )
    # create new feature with transformed df
    transformed_df = feature_creator.apply_feature_creation(transformed_df)
        
    try:
        # 
        # 1. Company Type Encoding
        categorical_mappings = {
            'ResidencyStatus': {
                "Permanent Resident": 0,
                "Temporary Visa": 1,
                "Citizen": 2,
            },
            'EligibilityStatus': {
                'Declined': -1,
                'Under Review': 0,
                'Qualified': 1
            },
            'EmploymentStatus': {
                "Unemployed": 0,
                "Employed": 1,
                "Self-Employed": 2,
            },
            'MaritalStatus': {
                'Single': 0,
                'Married': 1,
                'Divorced': 2,
                'Widowed': 3
            },
            'HomeOwnershipStatus': {
                'Own': 0,
                'Rent': 1,
                'Mortgage': 2,
            },
            'LoanPurpose': {
                'Home': 0,
                'Auto': 1,
                'Education': 2,
                'Debt Consolidation': 3,
                'Business': 4
            },
            'HealthInsuranceStatus':{
                'Insured': 1,
                'Uninsured': 0,
            },
            'LifeInsuranceStatus':{
                'Insured': 1,
                'Uninsured': 0,
            },
            'CarInsuranceStatus':{
                'Insured': 1,
                'Uninsured': 0,
            },
            'HomeInsuranceStatus':{
                'Insured': 1,
                'Uninsured': 0,
            },
            'EducationLevel':{
                'High School': 0,
                'Associate':1,
                'Bachelor':2,
                'Master':3,
                'Doctorate':4
            },
            'EmployerType': {
                'Public': 0,
                'Private': 1,
                'Self-Employed': 2,
                'Other': 3
            },
            'FraudType':{
                'Identity Theft': 1,
                'Income Manipulation': 2,
                'Employment Fabrication': 3,
                'Asset Inflation': 4,
                'Synthetic Identity': 5,
                'No Fraud': 0
            },
        }
        for column, mapping in categorical_mappings.items():
            transformed_df = feature_creator.apply_categorical_encoding(
                transformed_df,
                column,
                mapping=mapping
            )
        return transformed_df
     
    except Exception as e:
        logger.error(f"Error in Feature Engineering Step : {e}")
        
    return transformed_df
