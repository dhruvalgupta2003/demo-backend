# # import pickle
# # from sklearn.pipeline import Pipeline
# # import pandas as pd
# # import numpy as np

# # # Load the model
# # with open('/home/innobit/Desktop/work/Loan_APP/Backend/models/business_loan_models/business_loan_fraud_detection_model.pkl', 'rb') as file:
# #     model = pickle.load(file)

# # # import mlflow
# # # logged_model = 'runs:/64f8a2df6d774841b7f0c7e7d7b764b5/model'

# # # # Load model as a PyFuncModel.
# # # loaded_model = mlflow.pyfunc.load_model(logged_model)

# # # # Predict on a Pandas DataFrame.
# # # import pandas as pd

# # # Get the first row of the test data as the input
# # # input_data = x_test.iloc[0].to_dict()
# # input_data = {
# #   "CompanyType": 3.0,
# #   "NumberOfEmployees": 1139.0,
# #   "YearsInBusiness": 26.0,
# #   "CompanyCreditScore": 511.0,
# #   "CompanyAccountsStatus": 1.0,
# #   "Cash": 348513.75,
# #   "AccountsReceivable": 102231.01,
# #   "Inventory": 364862.92,
# #   "CurrentInvestments": 176573.27,
# #   "FixedAssets": 3626027.64,
# #   "AccountsPayable": 459808.5,
# #   "ShortTermDebt": 136454.42,
# #   "AccruedLiabilities": 101441.01,
# #   "LongTermDebt": 1868087.83,
# #   "Revenue": 7494593.94,
# #   "AnnualTurnover": 91258026.67,
# #   "CostOfGoodsSold": 2801314.18,
# #   "OperatingExpenses": 813655.01,
# #   "InterestExpense": 104285.05,
# #   "LoanAmount": 4841087.03,
# #   "LoanPurpose": 4.0,
# #   "LoanDuration": 5.0,
# #   "PreferredInterestRate": 6.04,
# #   "CollateralOffered": 2.0,
# #   "GuarantorDetails": 1.0,
# #   "PreviousLoans": 4.0,
# #   "PreviousLoanDefaults": 1.0,
# #   "AccountingMethodUsed": 1.0,
# #   "AccountantDetails": 1.0,
# #   "VATRegistrationNumber": 0.0,
# #   "CurrentAssets": 992180.95,
# #   "TotalAssets": 4618208.59,
# #   "CurrentLiabilities": 697703.93,
# #   "TotalLiabilities": 2565791.76,
# #   "TotalEquity": 2052416.83,
# #   "GrossProfit": 4693279.76,
# #   "OperatingIncome": 3879624.75,
# #   "NetProfit": 3775339.7,
# #   "CurrentRatio": 1.4220658754208249,
# #   "QuickRatio": 0.8991178106163168,
# #   "InventoryTurnover": 7.677716825815022,
# #   "DebtToEquityRatio": 1.25013190424871,
# #   "OperatingMargin": 0.5176564308966417,
# #   "ReturnOnAssets": 0.8174900779005307,
# #   "WorkingCapital": 294477.0199999999,
# #   "NetProfitMargin": 0.5037417277339511,
# #   "CashFlowFromOperations": 3739581.951,
# #   "LoanToTurnoverRatio": 0.645943872177283,
# #   "AssetTurnoverRatio": 1.6228357368327533,
# #   "EmployeeProductivity": 6579.977120280949,
# #   "LoanPerEmployee": 4250.295899912204,
# #   "EligibilityStatus": 0.0,
# #   "TurnoverRatio": 18.85073044638076,
# #   "ProfitRatio": 0.7798537139705171,
# #   "RiskScore": 25.0,
# #   "Creditworthiness": 54.686994670783406
# # }

# # # # print(input_data.isna().sum())  # Prints count of NaNs per column

# # # print(input_data)


# # # # Convert the input dictionary to a DataFrame

# # # input_array = input_df.to_numpy()
# # # input_data = {
# # #   "CreditScore": 750.0,
# # #   "AnnualIncome": 60000.0,
# # #   "LoanAmount": 20000.0,
# # #   "LoanDuration": 5,
# # #   "Age": 30,
# # #   "ResidencyStatus": 1,
# # #   "YearsInUK": 5,
# # #   "EmploymentStatus": 1,
# # #   "MaritalStatus": 1,
# # #   "RetirementAge": 65,
# # #   "NumberOfDependents": 2,
# # #   "EducationLevel": 3,
# # #   "HomeOwnershipStatus": 1,
# # #   "MonthlyDebtPayments": 500.0,
# # #   "CreditCardUtilizationRate": 0.3,
# # #   "NumberOfOpenCreditLines": 3,
# # #   "NumberOfCreditInquiries": 2,
# # #   "DebtToIncomeRatio": 0.25,
# # #   "BankruptcyHistory": 0,
# # #   "LoanPurpose": 1,
# # #   "PreviousLoanDefaults": 0,
# # #   "InterestRate": 3.5,
# # #   "PaymentHistory": 1,
# # #   "SavingsAccountBalance": 5000.0,
# # #   "TotalAssets": 100000.0,
# # #   "TotalLiabilities": 40000.0,
# # #   "NetWorth": 60000.0,
# # #   "LengthOfCreditHistory": 10,
# # #   "RentPayments": 1000.0,
# # #   "HealthInsuranceStatus": 1,
# # #   "LifeInsuranceStatus": 1,
# # #   "CarInsuranceStatus": 1,
# # #   "HomeInsuranceStatus": 1,
# # #   "MonthlySavings": 300.0,
# # #   "AnnualBonuses": 2000.0,
# # #   "AnnualExpenses": 25000.0,
# # #   "EmployerType": 1,
# # #   "JobTenure": 3,
# # #   "IsFraud":1,
# # #   "FraudType":2,
# # #   "IncomeToAssetRatio": 0.6,
# # #   "DebtPaymentToIncomeRatio": 0.2,
# # #   "AssetToLiabilityRatio": 2.5,
# # #   "CreditScoreToHistoryRatio": 75.0,
# # #   "EligibilityStatus": 1,
# # #   "SavingsToIncomeRatio": 0.1,
# # #   "LoanToIncomeRatio": 0.33,
# # #   "MonthlyIncomeToDebtRatio": 0.12,
# # #   "RiskScore": 45.0,
# # #   "Creditworthiness": 80.0
# # # }

# # input_df = pd.DataFrame([input_data])

# # # # Predict the output
# # prediction = model.predict(input_df)
# # prediction_prob = model.predict_proba(input_df)
# # print(prediction)

# # print(prediction_prob, ';..........')
# # # print(prediction_prob[0][prediction])
# # # print(prediction)


# # # Map fraud type index to string
# # # fraud_type_mapping = {
# # #     'Identity Theft': 1,
# # #     'Income Manipulation': 2,
# # #     'Employment Fabrication': 3,
# # #     'Asset Inflation': 4,
# # #     'Synthetic Identity': 5,
# # #     'No Fraud': 0
# # # }

# # # fraud_type_index = prediction[0]
# # # fraud_type = list(fraud_type_mapping.keys())[fraud_type_index]
# # # fraud_type_probability = prediction[0][1] if isinstance(prediction[0], (list, np.ndarray)) else prediction[0]
# import os
# from steps.business_loan.document_processing_step.document_splitter_step import document_splitter_step

# split_files = document_splitter_step(
#     input_directory=os.path.join(os.environ.get('BASE_DIR'), 'data/uploads/income_statement')
# )
# print(f"Split PDF paths: {split_files}")

# from steps.business_loan.document_processing_step.document_extraction_step import document_extraction_step

# extracted_documents = document_extraction_step(input_directory="/home/innobit/Desktop/work/Loan_APP/Backend/data/document_splits")
# print(extracted_documents)
#     response = pdf_extraction_step(input_directory='/home/innobit/Desktop/work/Loan_APP/Backend/data/split_pdfs')
#     print(response)

from steps.business_loan.document_processing_step.json_cleaning_step import json_cleaning_step

response = json_cleaning_step(
    json_file_path="/home/innobit/Desktop/work/Loan_APP/Backend/data/processed/json/response_data.json",
    clean_directory_path="/home/innobit/Desktop/work/Loan_APP/Backend/data/document_splits"
)
if response:
    print(f"Cleaned JSON saved to: {response}")
else:
    print("JSON cleaning failed")

# from steps.business_loan.document_processing_step.text_to_json_step import text_to_json_step

# res = text_to_json_step(input_directory='/home/innobit/Desktop/work/Loan_APP/Backend/data/cleaned_text_files')