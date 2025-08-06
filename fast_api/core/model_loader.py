import os
import joblib
from pathlib import Path
from typing import Optional

class ModelLoader:
    def __init__(self):
        self.business_fraud_detection_model = None
        self.business_fraud_type_classification_model = None
        self.business_loan_approval_prediction_model = None
        self.personal_fraud_detection_model = None
        self.personal_fraud_type_classification_model = None
        self.personal_loan_approval_model = None
    
    async def load_business_fraud_detection_model(self):
        try:
            model_path = os.path.join(os.environ.get('BASE_DIR'), "models", "business_loan_models" ,"business_loan_fraud_detection_model.pkl")
            self.business_fraud_detection_model = joblib.load(model_path)
        except Exception as e:
            raise Exception(f"Failed to load fraud detection model from file: {str(e)}")

    async def load_business_fraud_type_classification_model(self):
        try:
            model_path = os.path.join(os.environ.get('BASE_DIR'), "models", "business_loan_models" ,"business_loan_fraud_type_classification_model.pkl")
            self.business_fraud_type_classification_model= joblib.load(model_path)
        except Exception as e:
            raise Exception(f"Failed to load fraud type classification model from file: {str(e)}")

    async def load_business_loan_approval_prediction_model(self):
        try:
            model_path = os.path.join(os.environ.get('BASE_DIR'), "models", "business_loan_models" ,"business_loan_approval_prediction_model.pkl")
            self.business_loan_approval_prediction_model= joblib.load(model_path)
        except Exception as e:
            raise Exception(f"Failed to load approval prediction model from file: {str(e)}")
        
    
    async def load_personal_fraud_detection_model(self):
        try:
            model_path = os.path.join(os.environ.get('BASE_DIR'), "models", "personal_loan_models", "personal_loan_fraud_detection_model.pkl")
            self.personal_fraud_detection_model = joblib.load(model_path)
        except Exception as e:
            raise Exception(f"Failed to load personal fraud detection model from file: {str(e)}")

    async def load_personal_fraud_type_classification_model(self):
        try:
            model_path = os.path.join(os.environ.get('BASE_DIR'), "models", "personal_loan_models", "personal_loan_fraud_type_classification_model.pkl")
            self.personal_fraud_type_classification_model = joblib.load(model_path)
        except Exception as e:
            raise Exception(f"Failed to load personal fraud type classification model from file: {str(e)}")

    async def load_personal_loan_approval_model(self):
        try:
            model_path = os.path.join(os.environ.get('BASE_DIR'), "models", "personal_loan_models", "personal_loan_approval_prediction_model.pkl")
            self.personal_loan_approval_model = joblib.load(model_path)
        except Exception as e:
            raise Exception(f"Failed to load personal loan approval model from file: {str(e)}")
