from pydantic import BaseModel
from typing import Optional, Dict

class FraudDetectionPredictionResponse(BaseModel):
    is_fraud: bool
    fraud_probability: float
    confidence_score: float
    
class FraudTypePredictionResponse(BaseModel):
    fraud_type: str
    fraud_type_probability: float
    confidence_score: float

class LoanApprovalPredictionResponse(BaseModel):
    loan_approved: bool
    loan_approved_probability: float
    confidence_score: float

class BusinessLoanEligibilityCheckResponse(BaseModel):
    eligibility_status: str
    criteria_results: Dict[str, str]

class PersonalLoanEligibilityCheckResponse(BaseModel):
    eligibility_status: str
    criteria_results: Dict[str,str]