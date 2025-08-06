import pandas as pd
import numpy as np
from datetime import datetime
from loguru import logger

def generate_business_loan_dataset(num_samples=100000, fraud_percentage=0.1):
    """
    Generate a dataset with both legitimate and fraudulent business loan applications.
    Financial ratios are calculated based on actual formulas rather than random generation.
    """
    np.random.seed(42)
    
    num_fraud = int(num_samples * fraud_percentage)
    num_legitimate = num_samples - num_fraud
    
    def generate_legitimate_business_entries(size):
        """Generate legitimate business loan applications with properly calculated financial ratios"""
        
        # Generate base financial statement items first
        base_data = {
            'CompanyType': np.random.choice(
                ["Private Limited Company", "Public Limited Company", "Partnership", "Sole Proprietorship"], 
                size
            ),
            'NumberOfEmployees': np.random.randint(10, 10001, size),
            'YearsInBusiness': np.random.randint(1, 51, size),
            'CompanyCreditScore': np.random.randint(300, 901, size),
            'CompanyAccountsStatus': np.random.choice(["Up to date", "Overdue"], size),
            
            # Balance Sheet Items
            'Cash': np.round(np.random.uniform(10000, 500000, size), 2),
            'AccountsReceivable': np.round(np.random.uniform(20000, 1000000, size), 2),
            'Inventory': np.round(np.random.uniform(50000, 2000000, size), 2),
            'CurrentInvestments': np.round(np.random.uniform(0, 200000, size), 2),
            'FixedAssets': np.round(np.random.uniform(100000, 5000000, size), 2),
            
            'AccountsPayable': np.round(np.random.uniform(10000, 500000, size), 2),
            'ShortTermDebt': np.round(np.random.uniform(20000, 800000, size), 2),
            'AccruedLiabilities': np.round(np.random.uniform(5000, 200000, size), 2),
            'LongTermDebt': np.round(np.random.uniform(50000, 2000000, size), 2),
            
            # Income Statement Items
            'Revenue': np.round(np.random.uniform(500000, 10000000, size), 2),
            "AnnualTurnover": np.round(np.random.uniform(100000, 500000000, size), 2),
            'CostOfGoodsSold': np.round(np.random.uniform(300000, 7000000, size), 2),
            'OperatingExpenses': np.round(np.random.uniform(100000, 2000000, size), 2),
            'InterestExpense': np.round(np.random.uniform(5000, 200000, size), 2),
            
            # Loan Application Details
            'LoanAmount': np.round(np.random.uniform(10000, 10000000, size), 2),
            'LoanPurpose': np.random.choice(
                ["Business Expansion", "Equipment Purchase", "Working Capital", 
                 "Debt Consolidation", "Other"], 
                size
            ),
            'LoanDuration': np.random.randint(1, 11, size),
            'PreferredInterestRate': np.round(np.random.uniform(3, 12, size), 2),
            'CollateralOffered': np.random.choice(
                ["Property", "Inventory", "No collateral", "Equipment"], 
                size
            ),
            'GuarantorDetails': np.random.choice(["Valid", "N/A"], size),
            'PreviousLoans': np.random.randint(0, 6, size),
            'PreviousLoanDefaults': np.random.randint(0, 2, size),
            'AccountingMethodUsed': np.random.choice(["Cash Basis", "Accrual Basis"], size),
            'AccountantDetails': np.random.choice(["Verified", "Unverified"], size),
            'VATRegistrationNumber': np.random.choice(["Valid", "Not applicable"], size),
        }
        
        # Calculate derived financial statement items
        base_data['CurrentAssets'] = (
            base_data['Cash'] + 
            base_data['AccountsReceivable'] + 
            base_data['Inventory'] + 
            base_data['CurrentInvestments']
        )
        
        base_data['TotalAssets'] = base_data['CurrentAssets'] + base_data['FixedAssets']
        
        base_data['CurrentLiabilities'] = (
            base_data['AccountsPayable'] + 
            base_data['ShortTermDebt'] + 
            base_data['AccruedLiabilities']
        )
        
        base_data['TotalLiabilities'] = base_data['CurrentLiabilities'] + base_data['LongTermDebt']
        
        # Calculate Equity
        base_data['TotalEquity'] = base_data['TotalAssets'] - base_data['TotalLiabilities']
        
        # Calculate Income Statement derived items
        base_data['GrossProfit'] = base_data['Revenue'] - base_data['CostOfGoodsSold']
        base_data['OperatingIncome'] = base_data['GrossProfit'] - base_data['OperatingExpenses']
        base_data['NetProfit'] = base_data['OperatingIncome'] - base_data['InterestExpense']
        
        # Calculate Financial Ratios
        # 1. Liquidity Ratios
        base_data['CurrentRatio'] = base_data['CurrentAssets'] / base_data['CurrentLiabilities']
        
        base_data['QuickRatio'] = (
            (base_data['CurrentAssets'] - base_data['Inventory']) / 
            base_data['CurrentLiabilities']
        )
        
        # 2. Efficiency Ratios
        base_data['InventoryTurnover'] = base_data['CostOfGoodsSold'] / base_data['Inventory']
        
        # 3. Leverage Ratios
        base_data['DebtToEquityRatio'] = base_data['TotalLiabilities'] / base_data['TotalEquity']
        
        # 4. Profitability Ratios
        base_data['OperatingMargin'] = base_data['OperatingIncome'] / base_data['Revenue']
        base_data['ReturnOnAssets'] = base_data['NetProfit'] / base_data['TotalAssets']
        
        # 5. Working Capital and Cash Flow
        base_data['WorkingCapital'] = base_data['CurrentAssets'] - base_data['CurrentLiabilities']
        
        # Add Net Profit Margin calculation
        base_data['NetProfitMargin'] = base_data['NetProfit'] / base_data['Revenue']
        
        # Simplified Cash Flow from Operations (in reality would be more complex)
        base_data['CashFlowFromOperations'] = (
            base_data['NetProfit'] + 
            (base_data['AccountsReceivable'] * 0.1) -  # Assume 10% of AR collected
            (base_data['AccountsPayable'] * 0.1)       # Assume 10% of AP paid
        )
        
        base_data['IsFraud'] = np.zeros(size)
        base_data['FraudType'] = ['No Fraud'] * size
        
        return base_data

    def generate_fraudulent_business_entries(size):
        """Generate fraudulent business loan applications with various fraud patterns"""
        data = generate_legitimate_business_entries(size)
        
        fraud_patterns = np.random.choice([
            'shell_company',
            'financial_statement_fraud',
            'collateral_fraud',
            'identity_theft',
            'straw_owner'
        ], size)
        
        for i in range(size):
            pattern = fraud_patterns[i]
            
            if pattern == 'shell_company':
                # Shell company with minimal assets but high reported profits
                data['Revenue'][i] *= 5  # Inflated revenue
                data['NumberOfEmployees'][i] = np.random.randint(1, 5)
                data['FixedAssets'][i] /= 10  # Minimal fixed assets
                data['CashFlowFromOperations'][i] *= 0.1  # Low actual cash flow
                data['FraudType'][i] = 'Shell Company'
                
            elif pattern == 'financial_statement_fraud':
                # Manipulated financial statements
                data['Revenue'][i] *= 3
                data['CostOfGoodsSold'][i] *= 0.5
                data['AccountsReceivable'][i] *= 4
                data['FraudType'][i] = 'Financial Statement Fraud'
                
            elif pattern == 'collateral_fraud':
                # Overvalued collateral
                data['FixedAssets'][i] *= 5
                data['Inventory'][i] *= 3
                data['LoanAmount'][i] = data['TotalAssets'][i] * 0.8
                data['FraudType'][i] = 'Collateral Fraud'
                
            elif pattern == 'identity_theft':
                # Stolen identity with mismatched financials
                data['CompanyCreditScore'][i] = np.random.randint(750, 851)
                data['YearsInBusiness'][i] = np.random.randint(10, 21)
                data['CashFlowFromOperations'][i] *= 0.2
                data['FraudType'][i] = 'Identity Theft'
                
            elif pattern == 'straw_owner':
                # Mismatched business metrics
                data['NumberOfEmployees'][i] = np.random.randint(1, 4)
                data['Revenue'][i] *= 4
                data['WorkingCapital'][i] *= 0.1
                data['FraudType'][i] = 'Straw Owner'
            
            # Recalculate financial ratios for fraudulent entries
            data['CurrentRatio'][i] = data['CurrentAssets'][i] / data['CurrentLiabilities'][i]
            data['QuickRatio'][i] = (data['CurrentAssets'][i] - data['Inventory'][i]) / data['CurrentLiabilities'][i]
            data['InventoryTurnover'][i] = data['CostOfGoodsSold'][i] / data['Inventory'][i]
            data['DebtToEquityRatio'][i] = data['TotalLiabilities'][i] / data['TotalEquity'][i]
            data['OperatingMargin'][i] = data['OperatingIncome'][i] / data['Revenue'][i]
            data['ReturnOnAssets'][i] = data['NetProfit'][i] / data['TotalAssets'][i]
            
            data['IsFraud'][i] = 1
        
        return data

    # Calculate business loan eligibility
    def check_business_eligibility(row):
        """
        Revised eligibility check with more balanced criteria and weighted scoring
        Target distribution: ~20% Qualified, ~30% Under Review, ~50% Declined
        """
        score = 0
        max_score = 100
        
        # Core Financial Health (40 points)
        if row['CompanyCreditScore'] >= 750:
            score += 15
        elif row['CompanyCreditScore'] >= 650:
            score += 10
        elif row['CompanyCreditScore'] >= 600:
            score += 5
            
        if row['CurrentRatio'] >= 1.5:
            score += 10
        elif row['CurrentRatio'] >= 1.2:
            score += 7
        elif row['CurrentRatio'] >= 1.0:
            score += 4
            
        if row['DebtToEquityRatio'] <= 1.5:
            score += 8
        elif row['DebtToEquityRatio'] <= 2.0:
            score += 5
        elif row['DebtToEquityRatio'] <= 2.5:
            score += 2
            
        if row['NetProfitMargin'] >= 0.10:
            score += 7
        elif row['NetProfitMargin'] >= 0.05:
            score += 5
        elif row['NetProfitMargin'] >= 0.02:
            score += 2
            
        # Business Stability (30 points)
        if row['YearsInBusiness'] >= 5:
            score += 10
        elif row['YearsInBusiness'] >= 3:
            score += 7
        elif row['YearsInBusiness'] >= 2:
            score += 4
            
        if row['PreviousLoanDefaults'] == 0:
            score += 10
        
        if row['CompanyAccountsStatus'] == "Up to date":
            score += 10
            
        # Loan Viability (30 points)
        if row['CashFlowFromOperations'] > 0:
            score += 10
            
        if row['LoanToTurnoverRatio'] <= 0.3:
            score += 10
        elif row['LoanToTurnoverRatio'] <= 0.5:
            score += 7
        elif row['LoanToTurnoverRatio'] <= 0.7:
            score += 4
            
        if row['WorkingCapital'] > 0:
            score += 10
        
        # Determine eligibility based on score
        if score >= 75:  # Top ~20%
            return 'Qualified'
        elif score >= 50:  # Next ~30%
            return 'Under Review'
        else:  # Bottom ~50%
            return 'Declined'
    
    def calculate_loan_score(row):
        """Calculate a loan score based on various business metrics"""
        score = 0
        
        # Company accounts status (20 points)
        if row['CompanyAccountsStatus'] == 'Up to date':
            score += 20
        
        # Credit score and years in business (25 points)
        score += min(25, (row['CompanyCreditScore'] - 300) // 24)  # 1 point per 24 credit score points above 300
        score += min(10, row['YearsInBusiness'])  # 1 point per year, up to 10
        
        # Collateral (15 points)
        if row['CollateralOffered'] != 'No collateral':
            score += 15
        
        # Financial health (25 points)
        turnover_ratio = row['AnnualTurnover'] / row['LoanAmount']
        profit_ratio = row['NetProfit'] / row['LoanAmount']
        score += min(15, int(turnover_ratio))  # Up to 15 points for turnover ratio
        score += min(10, int(profit_ratio * 2))  # Up to 10 points for profit ratio
        
        # Previous loan performance (10 points)
        if row['PreviousLoanDefaults'] == 0:
            score += 10
        
        # Company size and stability (5 points)
        if row['NumberOfEmployees'] > 50:
            score += 3
        if row['CompanyType'] in ['Public Limited Company', 'Private Limited Company']:
            score += 2
        
        return score

    def determine_loan_approval(row):
        """Determine if a loan should be approved based on the calculated score"""
        score = calculate_loan_score(row)
        return 1 if score >= 60 and row['IsFraud'] == 0 and row['EligibilityStatus'] == 'Qualified' else 0

    # Generate and combine data
    legitimate_data = generate_legitimate_business_entries(num_legitimate)
    fraudulent_data = generate_fraudulent_business_entries(num_fraud)
    
    combined_data = {}
    for key in legitimate_data.keys():
        combined_data[key] = np.concatenate([legitimate_data[key], fraudulent_data[key]])
    
    df = pd.DataFrame(combined_data)
    df = df.sample(frac=1).reset_index(drop=True)
    
    # Add derived features for fraud detection
    df['LoanToTurnoverRatio'] = df['LoanAmount'] / df['Revenue']
    df['AssetTurnoverRatio'] = df['Revenue'] / df['TotalAssets']
    df['EmployeeProductivity'] = df['Revenue'] / df['NumberOfEmployees']
    df['LoanPerEmployee'] = df['LoanAmount'] / df['NumberOfEmployees']
    df['EligibilityStatus'] = df.apply(check_business_eligibility, axis=1)
    # Add loan approval status based on eligibility and fraud status
    df['LoanApproved'] = df.apply(determine_loan_approval, axis=1)
    
    
    return df

# Generate dataset
df = generate_business_loan_dataset(num_samples=100000, fraud_percentage=0.1)

# Save to CSV
timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
filename = f'../../data/raw/business_loan_application_data_{timestamp}.csv'
df.to_csv(filename, index=False)

# Display statistics
logger.info("\nBusiness Loan Dataset Statistics:")
logger.info(f"Total applications: {len(df)}")
logger.info(f"Fraudulent applications: {df['IsFraud'].sum()}")
logger.info("\nFraud Types Distribution:")
logger.info(df['FraudType'].value_counts())
logger.info("\nEligibility Status Distribution:")
logger.info(df['EligibilityStatus'].value_counts())