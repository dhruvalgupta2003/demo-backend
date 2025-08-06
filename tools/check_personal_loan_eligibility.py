import pandas as pd
from pydantic import BaseModel
from typing import Dict

class PersonalLoanEligibilityResponse(BaseModel):
    eligibility_status: str
    criteria_results: Dict[str, str]

def check_personal_loan_eligibility(row):
    """
    Personal loan eligibility check with weighted scoring system.
    
    Parameters:
    row (pandas.Series): Row of applicant data.
    
    Returns:
    PersonalLoanEligibilityResponse: Includes eligibility status ('Qualified', 'Under Review', 'Declined') 
    and criteria results for each evaluated criterion.
    """
    score = 0
    criteria_results = {}

    # Credit and Financial Health (40 points)
    if row['CreditScore'] >= 750:
        score += 15
        criteria_results['CreditScore'] = 'Pass'
    elif row['CreditScore'] >= 650:
        score += 10
        criteria_results['CreditScore'] = 'Pass'
    elif row['CreditScore'] >= 600:
        score += 5
        criteria_results['CreditScore'] = 'Pass'
    else:
        criteria_results['CreditScore'] = 'Fail'
        
    if row['CreditCardUtilizationRate'] <= 0.3:
        score += 10
        criteria_results['CreditCardUtilizationRate'] = 'Pass'
    elif row['CreditCardUtilizationRate'] <= 0.4:
        score += 7
        criteria_results['CreditCardUtilizationRate'] = 'Pass'
    elif row['CreditCardUtilizationRate'] <= 0.5:
        score += 4
        criteria_results['CreditCardUtilizationRate'] = 'Pass'
    else:
        criteria_results['CreditCardUtilizationRate'] = 'Fail'
        
    if row['DebtToIncomeRatio'] <= 0.3:
        score += 8
        criteria_results['DebtToIncomeRatio'] = 'Pass'
    elif row['DebtToIncomeRatio'] <= 0.4:
        score += 5
        criteria_results['DebtToIncomeRatio'] = 'Pass'
    elif row['DebtToIncomeRatio'] <= 0.5:
        score += 2
        criteria_results['DebtToIncomeRatio'] = 'Pass'
    else:
        criteria_results['DebtToIncomeRatio'] = 'Fail'
        
    if row['NetWorth'] > row['LoanAmount'] * 2:
        score += 7
        criteria_results['NetWorth'] = 'Pass'
    elif row['NetWorth'] > row['LoanAmount']:
        score += 4
        criteria_results['NetWorth'] = 'Pass'
    elif row['NetWorth'] > 0:
        score += 2
        criteria_results['NetWorth'] = 'Pass'
    else:
        criteria_results['NetWorth'] = 'Fail'

    # Income and Employment Stability (30 points)
    if row['AnnualIncome'] >= 50000:
        score += 10
        criteria_results['AnnualIncome'] = 'Pass'
    elif row['AnnualIncome'] >= 35000:
        score += 7
        criteria_results['AnnualIncome'] = 'Pass'
    elif row['AnnualIncome'] >= 25000:
        score += 4
        criteria_results['AnnualIncome'] = 'Pass'
    else:
        criteria_results['AnnualIncome'] = 'Fail'
        
    if row['JobTenure'] >= 3:
        score += 10
        criteria_results['JobTenure'] = 'Pass'
    elif row['JobTenure'] >= 2:
        score += 7
        criteria_results['JobTenure'] = 'Pass'
    elif row['JobTenure'] >= 1:
        score += 4
        criteria_results['JobTenure'] = 'Pass'
    else:
        criteria_results['JobTenure'] = 'Fail'
        
    if row['EmploymentStatus'] in ['Employed', 'Self-Employed']:
        score += 10
        criteria_results['EmploymentStatus'] = 'Pass'
    else:
        criteria_results['EmploymentStatus'] = 'Fail'

    # Risk Factors and History (30 points)
    if row['LoanAmount'] <= 0.2 * row['AnnualIncome']:
        score += 10
        criteria_results['LoanAmount'] = 'Pass'
    elif row['LoanAmount'] <= 0.3 * row['AnnualIncome']:
        score += 7
        criteria_results['LoanAmount'] = 'Pass'
    elif row['LoanAmount'] <= 0.4 * row['AnnualIncome']:
        score += 4
        criteria_results['LoanAmount'] = 'Pass'
    else:
        criteria_results['LoanAmount'] = 'Fail'
        
    if row['LengthOfCreditHistory'] >= 5:
        score += 10
        criteria_results['LengthOfCreditHistory'] = 'Pass'
    elif row['LengthOfCreditHistory'] >= 3:
        score += 7
        criteria_results['LengthOfCreditHistory'] = 'Pass'
    elif row['LengthOfCreditHistory'] >= 1:
        score += 4
        criteria_results['LengthOfCreditHistory'] = 'Pass'
    else:
        criteria_results['LengthOfCreditHistory'] = 'Fail'
        
    if row['PreviousLoanDefaults'] == 0 and row['BankruptcyHistory'] == 0:
        score += 10
        criteria_results['RiskHistory'] = 'Pass'
    elif row['PreviousLoanDefaults'] == 0:
        score += 5
        criteria_results['RiskHistory'] = 'Pass'
    else:
        criteria_results['RiskHistory'] = 'Fail'

    # Basic Eligibility Requirements
    if not (row['Age'] >= 18 and row['ResidencyStatus'] in [0,1]):
        return PersonalLoanEligibilityResponse(
            eligibility_status="Declined", 
            criteria_results={"BasicRequirements": "Fail"}
        )

    # Determine overall eligibility based on score
    if score >= 75:
        eligibility_status = 'Qualified'
    elif score >= 50:
        eligibility_status = 'Under Review'
    else:
        eligibility_status = 'Declined'
        
    return PersonalLoanEligibilityResponse(
        eligibility_status=eligibility_status, 
        criteria_results=criteria_results
    )

if __name__ == "__main__":
#     input_data = {
#   "CreditScore": 750.0,
#   "AnnualIncome": 60000.0,
#   "LoanAmount": 20000.0,
#   "LoanDuration": 5,
#   "Age": 30,
#   "ResidencyStatus": 1,
#   "YearsInUK": 5,
#   "EmploymentStatus": 1,
#   "MaritalStatus": 1,
#   "RetirementAge": 65,
#   "NumberOfDependents": 2,
#   "EducationLevel": 3,
#   "HomeOwnershipStatus": 1,
#   "MonthlyDebtPayments": 500.0,
#   "CreditCardUtilizationRate": 0.3,
#   "NumberOfOpenCreditLines": 3,
#   "NumberOfCreditInquiries": 2,
#   "DebtToIncomeRatio": 0.25,
#   "BankruptcyHistory": 0,
#   "LoanPurpose": 1,
#   "PreviousLoanDefaults": 0,
#   "InterestRate": 3.5,
#   "PaymentHistory": 1,
#   "SavingsAccountBalance": 5000.0,
#   "TotalAssets": 100000.0,
#   "TotalLiabilities": 40000.0,
#   "NetWorth": 60000.0,
#   "LengthOfCreditHistory": 10,
#   "RentPayments": 1000.0,
#   "HealthInsuranceStatus": 1,
#   "LifeInsuranceStatus": 1,
#   "CarInsuranceStatus": 1,
#   "HomeInsuranceStatus": 1,
#   "MonthlySavings": 300.0,
#   "AnnualBonuses": 2000.0,
#   "AnnualExpenses": 25000.0,
#   "EmployerType": 1,
#   "JobTenure": 3,
#   "IsFraud": 0,
#   "FraudType": 2,
#   "IncomeToAssetRatio": 0.6,
#   "DebtPaymentToIncomeRatio": 0.2,
#   "AssetToLiabilityRatio": 2.5,
#   "CreditScoreToHistoryRatio": 75.0,
#   "EligibilityStatus": 1,
#   "SavingsToIncomeRatio": 0.1,
#   "LoanToIncomeRatio": 0.33,
#   "MonthlyIncomeToDebtRatio": 0.12,
#   "RiskScore": 45.0,
#   "Creditworthiness": 80.0
# }

# input_df = pd.Series(input_data)
# elibigility_status, criteria_results = check_personal_loan_eligibility(input_df)

# print(criteria_results, elibigility_status) 
    pass