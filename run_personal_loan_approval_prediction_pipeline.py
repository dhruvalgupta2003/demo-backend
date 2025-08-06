import click
from mlflow import get_tracking_uri
from pipelines.personal_loan.personal_loan_approval_prediction import personal_loan_approval_prediction
from loguru import logger

def main():
    """
    Run the ML Pipeline.
    """
    logger.info('Starting the Personal Loan Approval Prediction Pipeline.')
    # Run the pipeline
    run = personal_loan_approval_prediction()
    logger.info("\nTo inspect your experiment runs within the MLflow UI, run:\n"
        f"mlflow ui --backend-store-uri {get_tracking_uri()}\n"
        "Your runs are tracked within the 'personal_fraud_detection_deployment_pipeline' experiment."
    )
    logger.info('Personal Loan Approval Prediction Pipeline run completed successfully !.')

    

if __name__ == "__main__":
    main()