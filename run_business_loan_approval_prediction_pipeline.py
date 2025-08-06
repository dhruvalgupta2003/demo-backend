import click
from mlflow import get_tracking_uri
from pipelines.business_loan.business_loan_approval_prediction import business_loan_approval_prediction
from loguru import logger

def main():
    """
    Run the ML Pipeline.
    """
    logger.info('Starting the Business Loan Approval Prediction Pipeline.')
    # Run the pipeline
    run = business_loan_approval_prediction()
    logger.info("\nTo inspect your experiment runs within the MLflow UI, run:\n"
        f"mlflow ui --backend-store-uri {get_tracking_uri()}\n"
        "Your runs are tracked within the 'business_fraud_detection_deployment_pipeline' experiment."
    )
    logger.info('Business Loan Approval Prediction Pipeline run completed successfully !.')

    

if __name__ == "__main__":
    main()