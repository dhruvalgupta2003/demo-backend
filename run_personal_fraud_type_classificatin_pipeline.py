import click
from mlflow import get_tracking_uri
from pipelines.personal_loan.personal_fraud_type_classification import personal_fraud_type_classification
from loguru import logger

def main():
    """
    Run the ML Pipeline.
    """
    logger.info('Starting the Personal Fraud Type Classification Pipeline.')
    # Run the pipeline
    run = personal_fraud_type_classification()
    logger.info("\nTo inspect your experiment runs within the MLflow UI, run:\n"
        f"mlflow ui --backend-store-uri {get_tracking_uri()}\n"
        "Your runs are tracked within the 'personal_fraud_detection_deployment_pipeline' experiment."
    )
    logger.info('Personal Fraud Type Classification Pipeline run completed successfully !.')

    

if __name__ == "__main__":
    main()