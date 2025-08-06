 # Calculate business loan eligibility
def check_business_loan_eligibility(row):
    """
    Revised eligibility check with more balanced criteria and weighted scoring
    Target distribution: ~20% Qualified, ~30% Under Review, ~50% Declined
    """
    score = 0
    max_score = 100
    
    criteria_results = {}
    failure_reasons = {}
      # Core Financial Health (40 points)
    if row['CompanyCreditScore'] >= 750:
        score += 15
        criteria_results['CompanyCreditScore'] = 'Pass'
    elif row['CompanyCreditScore'] >= 650:
        score += 10
        criteria_results['CompanyCreditScore'] = 'Pass'
    elif row['CompanyCreditScore'] >= 600:
        score += 5
        criteria_results['CompanyCreditScore'] = 'Pass'
    else:
        criteria_results['CompanyCreditScore'] = 'Fail'
        failure_reasons['CompanyCreditScore'] = f'Credit score ({row["CompanyCreditScore"]}) below minimum requirement of 600'


    if row['CurrentRatio'] >= 1.5:
        score += 10
        criteria_results['CurrentRatio'] = 'Pass'
    elif row['CurrentRatio'] >= 1.2:
        score += 7
        criteria_results['CurrentRatio'] = 'Pass'
    elif row['CurrentRatio'] >= 1.0:
        score += 4
        criteria_results['CurrentRatio'] = 'Pass'
    else:
        criteria_results['CurrentRatio'] = 'Fail'
        failure_reasons['CurrentRatio'] = f'Current ratio ({row["CurrentRatio"]:.2f}) below minimum requirement of 1.0'

    if row['DebtToEquityRatio'] <= 1.5:
        score += 8
        criteria_results['DebtToEquityRatio'] = 'Pass'
    elif row['DebtToEquityRatio'] <= 2.0:
        score += 5
        criteria_results['DebtToEquityRatio'] = 'Pass'
    elif row['DebtToEquityRatio'] <= 2.5:
        score += 2
        criteria_results['DebtToEquityRatio'] = 'Pass'
    else:
        criteria_results['DebtToEquityRatio'] = 'Fail'
        failure_reasons['DebtToEquityRatio'] = f'Debt-to-equity ratio ({row["DebtToEquityRatio"]:.2f}) exceeds maximum limit of 2.5'

    if row['NetProfitMargin'] >= 0.10:
        score += 7
        criteria_results['NetProfitMargin'] = 'Pass'
    elif row['NetProfitMargin'] >= 0.05:
        score += 5
        criteria_results['NetProfitMargin'] = 'Pass'
    elif row['NetProfitMargin'] >= 0.02:
        score += 2
        criteria_results['NetProfitMargin'] = 'Pass'
    else:
        criteria_results['NetProfitMargin'] = 'Fail'
        failure_reasons['DebtToEquityRatio'] = f'Debt-to-equity ratio ({row["DebtToEquityRatio"]:.2f}) exceeds maximum limit of 2.5'

    # Business Stability (30 points)
    if row['YearsInBusiness'] >= 5:
        score += 10
        criteria_results['YearsInBusiness'] = 'Pass'
    elif row['YearsInBusiness'] >= 3:
        score += 7
        criteria_results['YearsInBusiness'] = 'Pass'
    elif row['YearsInBusiness'] >= 2:
        score += 4
        criteria_results['YearsInBusiness'] = 'Pass'
    else:
        criteria_results['YearsInBusiness'] = 'Fail'
        failure_reasons['DebtToEquityRatio'] = f'Debt-to-equity ratio ({row["DebtToEquityRatio"]:.2f}) exceeds maximum limit of 2.5'

    if row['PreviousLoanDefaults'] == 0:
        score += 10
        criteria_results['PreviousLoanDefaults'] = 'Pass'
    else:
        criteria_results['PreviousLoanDefaults'] = 'Fail'
        failure_reasons['CompanyAccountsStatus'] = 'Company accounts not in good standing'

    if row['CompanyAccountsStatus'] == 1:
        score += 10
        criteria_results['CompanyAccountsStatus'] = 'Pass'
    else:
        criteria_results['CompanyAccountsStatus'] = 'Fail'
        failure_reasons['CompanyAccountsStatus'] = 'Company accounts not in good standing'

    # Loan Viability (30 points)
    if row['CashFlowFromOperations'] > 0:
        score += 10
        criteria_results['CashFlowFromOperations'] = 'Pass'
    else:
        criteria_results['CashFlowFromOperations'] = 'Fail'
        failure_reasons['CashFlowFromOperations'] = f'Negative operating cash flow of {row["CashFlowFromOperations"]}'

    if row['LoanToTurnoverRatio'] <= 0.3:
        score += 10
        criteria_results['LoanToTurnoverRatio'] = 'Pass'
    elif row['LoanToTurnoverRatio'] <= 0.5:
        score += 7
        criteria_results['LoanToTurnoverRatio'] = 'Pass'
    elif row['LoanToTurnoverRatio'] <= 0.7:
        score += 4
        criteria_results['LoanToTurnoverRatio'] = 'Pass'
    else:
        criteria_results['LoanToTurnoverRatio'] = 'Fail'
        failure_reasons['LoanToTurnoverRatio'] = f'Loan-to-turnover ratio ({row["LoanToTurnoverRatio"]*100:.1f}%) exceeds maximum limit of 70%'

    if row['WorkingCapital'] > 0:
        score += 10
        criteria_results['WorkingCapital'] = 'Pass'
    else:
        criteria_results['WorkingCapital'] = 'Fail'
        failure_reasons['WorkingCapital'] = f'Negative working capital of {row["WorkingCapital"]}'

    # Determine eligibility based on score
    if score >= 75:
        eligibility_status = 'Qualified'
    elif score >= 50:
        eligibility_status = 'Under Review'
    else:
        eligibility_status = 'Declined'
    
    return criteria_results, eligibility_status, failure_reasons if failure_reasons else None