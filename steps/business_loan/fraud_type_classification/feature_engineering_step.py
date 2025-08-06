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
    print(df.info())
    feature_creator = FeatureEngineeringContext()
    # engineer new features
    ## 1. TurnoverRatio
    feature_creator.add_new_features(
        'TurnoverRatio',
        lambda df: df['AnnualTurnover'] / df['LoanAmount'],
        "Ratio of annual turnover to loan amount"
    )
    # create new feature
    transformed_df = feature_creator.apply_feature_creation(df)
    
    ## 2. ProfitRatio
    feature_creator.add_new_features(
        'ProfitRatio',
        lambda df: df['NetProfit'] / df['LoanAmount'],
        "Ratio of net profit to loan amount"
    )
    # create new feature with transformed df
    transformed_df = feature_creator.apply_feature_creation(transformed_df)
    ## 3. RiskScore
    def assess_risk_score(row):
        risk_score = 0

        # Financial health (0-25 points)
        if row['NetProfit'] < 0:
            risk_score += 25
        elif row['NetProfit'] / row['AnnualTurnover'] < 0.05:
            risk_score += 15
        elif row['NetProfit'] / row['AnnualTurnover'] < 0.10:
            risk_score += 5

        # Credit history (0-15 points)
        if row['PreviousLoanDefaults'] > 1:
            risk_score += 15
        elif row['PreviousLoanDefaults'] == 1:
            risk_score += 10

        # Company stability (0-10 points)
        if row['YearsInBusiness'] < 2:
            risk_score += 10
        elif row['YearsInBusiness'] < 5:
            risk_score += 5

        # Loan specifics (0-20 points)
        loan_to_turnover_ratio = row['LoanAmount'] / row['AnnualTurnover']
        if loan_to_turnover_ratio > 0.5:
            risk_score += 20
        elif loan_to_turnover_ratio > 0.3:
            risk_score += 10
        elif loan_to_turnover_ratio > 0.1:
            risk_score += 5

        # Turnover ratio (0-15 points)
        if row['TurnoverRatio'] < 0.5:
            risk_score += 15
        elif row['TurnoverRatio'] < 1:
            risk_score += 10
        elif row['TurnoverRatio'] < 1.5:
            risk_score += 5

        # Profit ratio (0-15 points)
        if row['ProfitRatio'] < 0.1:
            risk_score += 15
        elif row['ProfitRatio'] < 0.2:
            risk_score += 10
        elif row['ProfitRatio'] < 0.3:
            risk_score += 5

        # Collateral (0-10 points)
        if row['CollateralOffered'] == 'No collateral':
            risk_score += 10

        return risk_score
    
    feature_creator.add_new_features(
        'RiskScore',
        assess_risk_score,
        "Composite risk score based on multiple factors",
        row_wise=True
    )
    # create new feature with transformed df
    transformed_df = feature_creator.apply_feature_creation(transformed_df)
    
    ## 4. Creditworthiness
    def check_creditworthiness_score(row):
        credit_score = 0

        # Company Credit Score (0-30 points)
        credit_score += min(max(row['CompanyCreditScore'] - 300, 0) / 20, 30)

        # Profitability (0-20 points)
        profit_margin = row['NetProfit'] / row['AnnualTurnover'] if row['AnnualTurnover'] > 0 else 0
        credit_score += min(profit_margin * 100, 20)

        # Loan history (0-15 points)
        if row['PreviousLoanDefaults'] == 0:
            credit_score += 15
        else:
            credit_score += max(15 - row['PreviousLoanDefaults'] * 5, 0)

        # Business stability (0-10 points)
        credit_score += min(row['YearsInBusiness'], 10)

        # Current debt and loan amount (0-15 points)
        loan_to_turnover_ratio = row['LoanAmount'] / row['AnnualTurnover'] if row['AnnualTurnover'] > 0 else float('inf')
        if loan_to_turnover_ratio <= 0.1:
            credit_score += 15
        elif loan_to_turnover_ratio <= 0.3:
            credit_score += 10
        elif loan_to_turnover_ratio <= 0.5:
            credit_score += 5

        # Collateral (0-5 points)
        if row['CollateralOffered'] != 0:
            credit_score += 5

        # Company Type (0-5 points)
        if row['CompanyType'] == 1:
            credit_score += 5
        elif row['CompanyType'] == 0:
            credit_score += 3

        return max(0, min(credit_score, 100))
    
    feature_creator.add_new_features(
        'Creditworthiness',
        check_creditworthiness_score,
        "Composite creditworthiness score based on multiple factors",
        row_wise=True
    )
    # create new feature with transformed df
    transformed_df = feature_creator.apply_feature_creation(transformed_df)
        
    try:
        # 
        # 1. Company Type Encoding
        categorical_mappings = {
            'CompanyType': {
                'Public Limited Company': 0,
                'Private Limited Company': 1,
                'Partnership': 2,
                'Sole Proprietorship': 3
            },
            'CompanyAccountsStatus': {
                'Overdue': 0,
                'Up to date': 1
            },
            'LoanPurpose': {
                'Business Expansion': 1,
                'Equipment Purchase': 2,
                'Working Capital': 3,
                'Debt Consolidation': 4,
                'Other': 5
            },
            'AccountingMethodUsed': {
                'Cash Basis': 1,
                'Accrual Basis': 0
            },
            'CollateralOffered': {
                'Property': 1,
                'Inventory': 2,
                'Equipment': 3,
                'No collateral': 0
            },
            'AccountantDetails':{
                'Verified': 1,
                'Unverified': 0
            },
            'GuarantorDetails':{
                'Valid': 1,
                'N/A': 0
            },
            'VATRegistrationNumber':{
                'Valid': 1,
                'Not applicable': 0
            },
            'FraudType':{
                'No Fraud': 0,
                'Shell Company': 1,
                'Financial Statement Fraud': 2,
                'Collateral Fraud': 3,
                'Identity Theft': 4,
                'Straw Owner': 5
            },
            'EligibilityStatus':{
                'Declined': -1,
                'Under Review': 0,
                'Qualified': 1
            }  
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
