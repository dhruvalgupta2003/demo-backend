import pandas as pd
import numpy as np
from datetime import datetime
from loguru import logger

def generate_dataset(num_samples=100000, fraud_percentage=0.1):
    """
    Generate a dataset with both legitimate and fraudulent loan applications.
    
    Args:
        num_samples: Total number of samples to generate
        fraud_percentage: Percentage of fraudulent entries (0-1)
    """
    np.random.seed(42)  # For reproducibility
    
    # Calculate number of fraudulent entries
    num_fraud = int(num_samples * fraud_percentage)
    num_legitimate = num_samples - num_fraud
    
    def generate_legitimate_entries(size):
        """Generate legitimate loan applications"""
        return {
            'CreditScore': np.random.randint(300, 850, size),
            'AnnualIncome': np.random.normal(60000, 15000, size).astype(int),
            'LoanAmount': np.random.normal(20000, 5000, size).astype(int),
            'LoanDuration': np.random.randint(1, 30, size),
            'Age': np.random.randint(18, 70, size),
            'ResidencyStatus': np.random.choice(['Citizen', 'Permanent Resident', 'Temporary Visa'], size),
            'YearsInUK': np.random.randint(1, 30, size),
            'EmploymentStatus': np.random.choice(['Employed', 'Self-Employed'], size),
            'MaritalStatus': np.random.choice(['Single', 'Married', 'Divorced', 'Widowed'], size),
            'RetirementAge': np.random.randint(63, 70, size),
            'NumberOfDependents': np.random.randint(0, 5, size),
            'EducationLevel': np.random.choice(['High School', 'Associate', 'Bachelor', 'Master', 'Doctorate'], size),
            'HomeOwnershipStatus': np.random.choice(['Own', 'Rent', 'Mortgage'], size),
            'MonthlyDebtPayments': np.random.normal(500, 200, size).astype(int),
            'CreditCardUtilizationRate': np.random.uniform(0, 0.4, size),
            'NumberOfOpenCreditLines': np.random.randint(1, 10, size),
            'NumberOfCreditInquiries': np.random.randint(0, 5, size),
            'DebtToIncomeRatio': np.random.uniform(0, 0.4, size),
            'BankruptcyHistory': np.zeros(size),
            'LoanPurpose': np.random.choice(['Home', 'Auto', 'Education', 'Business', 'Debt Consolidation'], size),
            'PreviousLoanDefaults': np.zeros(size),
            'InterestRate': np.random.uniform(0.05, 0.15, size),
            'PaymentHistory': np.random.randint(0, 10, size),
            'SavingsAccountBalance': np.random.normal(10000, 5000, size).astype(int),
            'TotalAssets': np.random.normal(200000, 50000, size).astype(int),
            'TotalLiabilities': np.random.normal(50000, 20000, size).astype(int),
            'NetWorth': np.random.normal(150000, 30000, size).astype(int),
            'LengthOfCreditHistory': np.random.randint(2, 30, size),
            'RentPayments': np.random.normal(1000, 300, size).astype(int),
            'HealthInsuranceStatus': np.random.choice(['Insured', 'Uninsured'], size),
            'LifeInsuranceStatus': np.random.choice(['Insured', 'Uninsured'], size),
            'CarInsuranceStatus': np.random.choice(['Insured', 'Uninsured'], size),
            'HomeInsuranceStatus': np.random.choice(['Insured', 'Uninsured'], size),
            'MonthlySavings': np.random.normal(1000, 500, size).astype(int),
            'AnnualBonuses': np.random.normal(5000, 2000, size).astype(int),
            'AnnualExpenses': np.random.normal(30000, 10000, size).astype(int),
            'EmployerType': np.random.choice(['Private', 'Public', 'Self-Employed', 'Other'], size),
            'JobTenure': np.random.randint(1, 20, size),
            'IsFraud': np.zeros(size),
            'FraudType': ['No Fraud'] * size
        }

    def generate_fraudulent_entries(size):
        """Generate fraudulent loan applications with various fraud patterns"""
        data = generate_legitimate_entries(size)  # Start with legitimate-looking data
        
        # Distribute fraud cases among different patterns
        fraud_patterns = np.random.choice([
            'identity_theft',
            'income_manipulation',
            'employment_fabrication',
            'asset_inflation',
            'synthetic_identity'
        ], size)
        
        for i in range(size):
            pattern = fraud_patterns[i]
            
            if pattern == 'identity_theft':
                # Inconsistent identity information
                data['Age'][i] = np.random.randint(18, 25)  # Young age
                data['JobTenure'][i] = np.random.randint(10, 20)  # Impossible job tenure
                data['LengthOfCreditHistory'][i] = np.random.randint(20, 30)  # Impossible credit history
                data['FraudType'][i] = 'Identity Theft'

            elif pattern == 'income_manipulation':
                # Inflated income with inconsistent indicators
                data['AnnualIncome'][i] = np.random.normal(200000, 50000)  # Suspiciously high
                data['MonthlyDebtPayments'][i] = np.random.normal(100, 50)  # Suspiciously low
                data['TotalAssets'][i] = np.random.normal(50000, 10000)  # Inconsistent with income
                data['FraudType'][i] = 'Income Manipulation'

            elif pattern == 'employment_fabrication':
                # Fake employment details
                data['EmploymentStatus'][i] = 'Employed'
                data['JobTenure'][i] = 0
                data['AnnualIncome'][i] = np.random.normal(100000, 20000)
                data['MonthlyDebtPayments'][i] = np.random.normal(5000, 1000)
                data['FraudType'][i] = 'Employment Fabrication'

            elif pattern == 'asset_inflation':
                # Inflated assets with inconsistent liability ratios
                data['TotalAssets'][i] = np.random.normal(1000000, 200000)
                data['TotalLiabilities'][i] = np.random.normal(20000, 5000)
                data['MonthlyDebtPayments'][i] = np.random.normal(200, 50)
                data['FraudType'][i] = 'Asset Inflation'

            elif pattern == 'synthetic_identity':
                # Perfect-looking application with inconsistent history
                data['CreditScore'][i] = np.random.randint(750, 850)
                data['LengthOfCreditHistory'][i] = 0
                data['NumberOfOpenCreditLines'][i] = np.random.randint(10, 15)
                data['YearsInUK'][i] = 0
                data['FraudType'][i] = 'Synthetic Identity'

            data['IsFraud'][i] = 1

        return data

    # Generate legitimate and fraudulent entries
    legitimate_data = generate_legitimate_entries(num_legitimate)
    fraudulent_data = generate_fraudulent_entries(num_fraud)
    
    # Combine legitimate and fraudulent data
    combined_data = {}
    for key in legitimate_data.keys():
        combined_data[key] = np.concatenate([legitimate_data[key], fraudulent_data[key]])
    
    # Create DataFrame and shuffle
    df = pd.DataFrame(combined_data)
    df = df.sample(frac=1).reset_index(drop=True)
    
    # Add derived features useful for fraud detection
    df['IncomeToAssetRatio'] = df['AnnualIncome'] / df['TotalAssets']
    df['DebtPaymentToIncomeRatio'] = (df['MonthlyDebtPayments'] * 12) / df['AnnualIncome']
    df['AssetToLiabilityRatio'] = df['TotalAssets'] / df['TotalLiabilities']
    df['CreditScoreToHistoryRatio'] = df['CreditScore'] / (df['LengthOfCreditHistory'] + 1)

    # Check Eligibility
    def check_eligibility(row):
        """
        Personal loan eligibility check with weighted scoring system
        Target distribution: Qualified, Under Review, Declined
        
        Parameters:
        row (pandas.Series): Row of applicant data
        
        Returns:
        str: 'Qualified', 'Under Review', or 'Declined'
        """
        score = 0
        max_score = 100
        
        # Credit and Financial Health (40 points)
        if row['CreditScore'] >= 750:
            score += 15
        elif row['CreditScore'] >= 650:
            score += 10
        elif row['CreditScore'] >= 600:
            score += 5
            
        if row['CreditCardUtilizationRate'] <= 0.3:
            score += 10
        elif row['CreditCardUtilizationRate'] <= 0.4:
            score += 7
        elif row['CreditCardUtilizationRate'] <= 0.5:
            score += 4
            
        if row['DebtToIncomeRatio'] <= 0.3:
            score += 8
        elif row['DebtToIncomeRatio'] <= 0.4:
            score += 5
        elif row['DebtToIncomeRatio'] <= 0.5:
            score += 2
            
        if row['NetWorth'] > row['LoanAmount'] * 2:
            score += 7
        elif row['NetWorth'] > row['LoanAmount']:
            score += 4
        elif row['NetWorth'] > 0:
            score += 2
            
        # Income and Employment Stability (30 points)
        if row['AnnualIncome'] >= 50000:
            score += 10
        elif row['AnnualIncome'] >= 35000:
            score += 7
        elif row['AnnualIncome'] >= 25000:
            score += 4
            
        if row['JobTenure'] >= 3:
            score += 10
        elif row['JobTenure'] >= 2:
            score += 7
        elif row['JobTenure'] >= 1:
            score += 4
            
        if row['EmploymentStatus'] in ['Employed', 'Self-Employed']:
            score += 10
            
        # Risk Factors and History (30 points)
        if row['LoanAmount'] <= 0.2 * row['AnnualIncome']:
            score += 10
        elif row['LoanAmount'] <= 0.3 * row['AnnualIncome']:
            score += 7
        elif row['LoanAmount'] <= 0.4 * row['AnnualIncome']:
            score += 4
            
        if row['LengthOfCreditHistory'] >= 5:
            score += 10
        elif row['LengthOfCreditHistory'] >= 3:
            score += 7
        elif row['LengthOfCreditHistory'] >= 1:
            score += 4
            
        if (row['PreviousLoanDefaults'] == 0 and 
            row['BankruptcyHistory'] == 0):
            score += 10
        elif row['PreviousLoanDefaults'] == 0:
            score += 5
            
        # Basic Eligibility Requirements (must meet all)
        if not (row['Age'] >= 18 and 
                row['ResidencyStatus'] in ['Citizen', 'Permanent Resident']):
            return 'Declined'
        
        # Determine eligibility based on score
        if score >= 75:  
            return 'Qualified'
        elif score >= 50:  
            return 'Under Review'
        else:
            return 'Declined'

    # Apply the function to the dataframe
    df['EligibilityStatus'] = df.apply(check_eligibility, axis=1)

    def calculate_loan_score(row):
        """
        Calculate a comprehensive loan score based on personal loan application features.
        Score ranges from 0-100, with higher scores indicating better creditworthiness.
        
        Args:
            row: pandas Series containing loan application features
            
        Returns:
            int: Calculated loan score (0-100)
        """
        score = 0
        
        # Credit and Financial History (30 points)
        # Credit Score (0-10 points)
        if row['CreditScore'] >= 750:
            score += 10
        elif row['CreditScore'] >= 700:
            score += 8
        elif row['CreditScore'] >= 650:
            score += 6
        elif row['CreditScore'] >= 600:
            score += 4
        
        # Credit History Quality (0-10 points)
        credit_history_score = 0
        if row['LengthOfCreditHistory'] >= 10:
            credit_history_score += 4
        elif row['LengthOfCreditHistory'] >= 5:
            credit_history_score += 2
        
        if row['NumberOfCreditInquiries'] <= 2:
            credit_history_score += 3
        elif row['NumberOfCreditInquiries'] <= 4:
            credit_history_score += 1
        
        if row['PaymentHistory'] >= 8:
            credit_history_score += 3
        elif row['PaymentHistory'] >= 6:
            credit_history_score += 1
        
        score += credit_history_score
        
        # Debt Management (0-10 points)
        debt_score = 0
        if row['CreditCardUtilizationRate'] <= 0.3:
            debt_score += 4
        elif row['CreditCardUtilizationRate'] <= 0.5:
            debt_score += 2
        
        if row['DebtToIncomeRatio'] <= 0.3:
            debt_score += 3
        elif row['DebtToIncomeRatio'] <= 0.4:
            debt_score += 1
        
        if row['NumberOfOpenCreditLines'] <= 5:
            debt_score += 3
        elif row['NumberOfOpenCreditLines'] <= 8:
            debt_score += 1
        
        score += debt_score
        
        # Income and Employment (25 points)
        # Income Assessment (0-10 points)
        income_score = 0
        if row['AnnualIncome'] >= 80000:
            income_score += 10
        elif row['AnnualIncome'] >= 60000:
            income_score += 8
        elif row['AnnualIncome'] >= 40000:
            income_score += 6
        elif row['AnnualIncome'] >= 30000:
            income_score += 4
        
        score += income_score
        
        # Employment Stability (0-15 points)
        employment_score = 0
        if row['EmploymentStatus'] == 'Employed':
            employment_score += 5
        elif row['EmploymentStatus'] == 'Self-Employed':
            employment_score += 3
        
        if row['JobTenure'] >= 5:
            employment_score += 5
        elif row['JobTenure'] >= 3:
            employment_score += 3
        elif row['JobTenure'] >= 1:
            employment_score += 1
        
        if row['AnnualBonuses'] > 0:
            employment_score += 5
        elif row['AnnualBonuses'] > row['AnnualIncome'] * 0.05:
            employment_score += 3
        
        score += employment_score
        
        # Assets and Net Worth (25 points)
        # Asset Quality (0-15 points)
        asset_score = 0
        if row['TotalAssets'] >= row['LoanAmount'] * 3:
            asset_score += 5
        elif row['TotalAssets'] >= row['LoanAmount'] * 2:
            asset_score += 3
        
        if row['SavingsAccountBalance'] >= row['LoanAmount'] * 0.5:
            asset_score += 5
        elif row['SavingsAccountBalance'] >= row['LoanAmount'] * 0.25:
            asset_score += 3
        
        if row['NetWorth'] >= row['LoanAmount'] * 4:
            asset_score += 5
        elif row['NetWorth'] >= row['LoanAmount'] * 2:
            asset_score += 3
        
        score += asset_score
        
        # Monthly Savings and Expenses (0-10 points)
        savings_score = 0
        if row['MonthlySavings'] >= row['MonthlyDebtPayments'] * 2:
            savings_score += 5
        elif row['MonthlySavings'] >= row['MonthlyDebtPayments']:
            savings_score += 3
        
        if row['AnnualExpenses'] <= row['AnnualIncome'] * 0.5:
            savings_score += 5
        elif row['AnnualExpenses'] <= row['AnnualIncome'] * 0.7:
            savings_score += 3
        
        score += savings_score
        
        # Risk Factors and Insurance (20 points)
        # Insurance Coverage (0-10 points)
        insurance_score = 0
        for insurance in ['HealthInsuranceStatus', 'LifeInsuranceStatus', 
                        'CarInsuranceStatus', 'HomeInsuranceStatus']:
            if row[insurance] == 'Insured':
                insurance_score += 2.5
        
        score += insurance_score
        
        # Risk Factors (0-10 points)
        if row['BankruptcyHistory'] == 0:
            score += 5
        
        if row['PreviousLoanDefaults'] == 0:
            score += 5
        
        # Apply penalties for high-risk indicators
        if row['Age'] < 25:
            score -= 5
        
        if row['YearsInUK'] < 2:
            score -= 5
        
        # Ensure score stays within 0-100 range
        return max(0, min(100, score))

    def determine_loan_approval(row):
        """Determine if a loan should be approved based on the calculated score"""
        score = calculate_loan_score(row)
        return 1 if score >= 60 and row['IsFraud'] == 0 and row['EligibilityStatus'] == 'Qualified' else 0

    df['LoanApproved'] = df.apply(determine_loan_approval, axis=1)

    return df
# Generate dataset
df = generate_dataset(num_samples=100000, fraud_percentage=0.1)

# Save to CSV
timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
filename = f'../../data/raw/personal_loan_application_data_{timestamp}.csv'
df.to_csv(filename, index=False)

# Display some statistics
logger.info("\nPersonal Loan Dataset Statistics:")
logger.info(f"Total samples: {len(df)}")
logger.info(f"Fraudulent applications: {df['IsFraud'].sum()}")
logger.info("\nFraud Types Distribution:")
logger.info(df['FraudType'].value_counts())
logger.info("\nEligibility Status Distribution:")
logger.info(df['EligibilityStatus'].value_counts())
logger.info('\nLoan Approved Status Distribution:')
logger.info(df['LoanApproved'].value_counts())