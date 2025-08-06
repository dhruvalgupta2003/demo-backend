from typing import Tuple, Dict
from fastapi import HTTPException
from loguru import logger
import pandas as pd
import numpy as np

from tools.check_business_loan_eligibility import check_business_loan_eligibility
from ..models.business_loan import LoanApplication, LoanApplicationWithoutFraudType, BusinessLoanEligibilityCheckResponse, LoanFraudApplication,LoanApproval
from ..core.model_loader import ModelLoader
from ..models.response import FraudDetectionPredictionResponse, FraudTypePredictionResponse,LoanApprovalPredictionResponse

class BusinessLoanService:
    def __init__(self, model_loader:ModelLoader):
        self.model_loader = model_loader
    
    async def check_for_business_loan_eligibility(self, application:LoanApplication):
        try:
            input_data = pd.Series(application.dict())
            
            # Check Eligibility
            criteria_result, eligibility_status = check_business_loan_eligibility(input_data)

            return BusinessLoanEligibilityCheckResponse(
                eligibility_status=eligibility_status,
                criteria_results=criteria_result
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
    
    async def predict_business_fraud(self, application: LoanFraudApplication):
        # Check if the model is loaded
        if self.model_loader.business_fraud_detection_model is None:
            raise HTTPException(
                status_code=503,
                detail="Model is not loaded. Please try again later."
            )
        
        try:
            # Convert the application data to DataFrame
            input_data = pd.DataFrame([application.dict()])
            
            # Convert integer columns to floats if they may contain missing values
            for col in input_data.select_dtypes(include=['int']).columns:
                if input_data[col].isnull().any():  # Convert only if there are missing values
                    input_data[col] = input_data[col].astype(float)

            # Make prediction
            prediction = self.model_loader.business_fraud_detection_model.predict_proba(input_data)
            logger.info(prediction)
            
            # Assuming predict_proba output is a probability for fraud in the second column
            fraud_probability = prediction[0][1] if isinstance(prediction[0], (list, np.ndarray)) else prediction[0]
            is_fraud = fraud_probability > 0.5
            
            # Prepare and return the response
            return FraudDetectionPredictionResponse(
                fraud_probability=float(fraud_probability),
                is_fraud=bool(is_fraud),
                confidence_score=float(fraud_probability if isinstance(fraud_probability, (int, float)) else np.max(prediction[0]))
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))


    async def predict_business_fraud_type(self, application: LoanApplicationWithoutFraudType):
        if self.model_loader.business_fraud_type_classification_model is None:
            raise HTTPException(
                status_code=503,
                detail="Model is not loaded. Please try again later."
            )

        try:
            input_data = pd.DataFrame([application.dict()])
            print(input_data)
            # input_array = input_data.to_numpy()
            
            # Make prediction
            prediction = self.model_loader.business_fraud_type_classification_model.predict(input_data)
            
            # Mapping of the fraud types to their corresponding numeric values
            fraud_type_mapping = {
                'No Fraud': 0,
                'Shell Company': 1,
                'Financial Statement Fraud': 2,
                'Collateral Fraud': 3,
                'Identity Theft': 4,
                'Straw Owner': 5
            }

            # Assuming prediction[0] returns an array-like structure and getting the predicted fraud type index
            fraud_type_index = prediction[0]  # This should be an integer index or a list/array
            
            # Map the fraud type index to the corresponding label
            # Assuming the model output corresponds directly to the fraud types listed
            # If prediction[0] is a class index, use this to get the fraud type
            fraud_type = list(fraud_type_mapping.keys())[fraud_type_index]
            
            # Get the fraud type probability (the second value in the prediction, or adjust as per your model's output format)
            fraud_type_probability = prediction[0][1] if isinstance(prediction[0], (list, np.ndarray)) else prediction[0]

            # Return the mapped fraud type and confidence score
            return FraudTypePredictionResponse(
                fraud_type= fraud_type,
                fraud_type_probability=float(fraud_type_probability),
                confidence_score=float(fraud_type_probability)
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Error during prediction: {str(e)}")

    async def predict_business_loan_approval_status(self, application: LoanApplication):
        if self.model_loader.business_loan_approval_prediction_model is None:
            raise HTTPException(
                status_code=503,
                detail="Model is not loaded. Please try again later."
            )
        try:
            # Convert application data to DataFrame
            input_data = pd.DataFrame([application.dict()])
            
            # Get probability scores
            probabilities = self.model_loader.business_loan_approval_prediction_model.predict_proba(input_data)
            
            if probabilities.shape != (1, 2):
                logger.error(f"Unexpected probability shape: {probabilities.shape}")
                raise ValueError("Model returned unexpected probability format")
            
            # Extract probability for approval (class 1)
            loan_approved_probability = float(probabilities[0, 1])
            
            # Determine approval status
            loan_approved = loan_approved_probability >= 0.5
            
            logger.info(f"Loan prediction: approved={loan_approved}, "
                    f"probability={loan_approved_probability:.3f}")
            
            return LoanApprovalPredictionResponse(
                loan_approved=int(loan_approved),
                loan_approved_probability=loan_approved_probability,
                confidence_score=loan_approved_probability
            )

        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

