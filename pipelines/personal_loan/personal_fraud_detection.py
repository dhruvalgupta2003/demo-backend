import os
from loguru import logger
from zenml.integrations.mlflow.mlflow_utils import get_tracking_uri
from steps.personal_loan.fraud_detection.data_ingestion_step import data_ingestion_step
from steps.personal_loan.fraud_detection.handle_missing_values_step import handle_missing_values_step
from steps.personal_loan.fraud_detection.feature_engineering_step import feature_engineering_step
from steps.personal_loan.fraud_detection.outlier_detection_step import outlier_detection_step
from steps.personal_loan.fraud_detection.data_splitter_step import data_splitter_step
from steps.personal_loan.fraud_detection.model_building_step import model_building_step
from steps.personal_loan.fraud_detection.model_evaluation_step import model_evaluation_step
from steps.personal_loan.fraud_detection.model_logging_step import model_logging_step
from zenml import pipeline, Model
from zenml.integrations.mlflow.steps import mlflow_model_deployer_step
from dotenv import load_dotenv

load_dotenv()

@pipeline(
    enable_cache=False,
    model=Model(
        name="personal_loan_fraud_detector"
    ))
def personal_fraud_detection():
    """Define an end-to-end machine learning pipeline for personal loan-fraud detection."""
    # Data Ingestion step
    data_file_path = os.path.join('/home/innobit/Desktop/work/Loan_APP/Backend', 'data', 'raw', 'personal_loan_application_data_20241107_124705.csv')
    raw_data = data_ingestion_step(file_path=data_file_path)
    
    # Handle Missing Values step
    filled_data = handle_missing_values_step(raw_data, strategy='constant', fill_value='N/A')
    
    # Feature Engineering step
    engineered_data = feature_engineering_step(filled_data)
    
    # Outlier Detection step
    clean_data = outlier_detection_step(engineered_data)
    
    # Data Splitting step
    X_train, X_test, y_train, y_test = data_splitter_step(clean_data, target_column='IsFraud')
    
    # Model Building Step
    model = model_building_step(X_train=X_train, y_train=y_train, ml_model='XGBOOST')
    
    # Model Logging Step
    model_uri = model_logging_step(model)
    
    # Model Evaluation step
    evaluation_metric, mse = model_evaluation_step(
        trained_model=model, X_test=X_test, y_test=y_test
    )
    
    # Deploy the model
    mlflow_model_deployer_step(
        model=model,
        deploy_decision=True,
        workers=3,
        timeout=300,
    )
    
    return model

if __name__ == "__main__":
    # run the pipeline
    run = personal_fraud_detection()