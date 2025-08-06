import click
from zenml.integrations.mlflow.mlflow_utils import get_tracking_uri
from zenml.integrations.mlflow.model_deployers.mlflow_model_deployer import (
    MLFlowModelDeployer
)
from pipelines.personal_loan.personal_fraud_detection import personal_fraud_detection
from loguru import logger
from dotenv import load_dotenv,set_key
load_dotenv()
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

def main():
    """
    Run the ML Pipeline.
    """
    
    # Run the pipeline
    logger.info('Starting the personal Fraud Detection Pipeline.')
    run = personal_fraud_detection()
    logger.info('Personal Fraud Detection Pipeline run completed successfully !.')

    logger.info("\nTo inspect your experiment runs within the MLflow UI, run:\n"
        f"mlflow ui --backend-store-uri {get_tracking_uri()}\n"
        "Your runs are tracked within the 'personal_fraud_detection_deployment_pipeline' experiment."
    )
    env_path = '.env'
    set_key(env_path,'MLFLOW_TRACKING_URI',get_tracking_uri())
    # model_name = "personal_loan_fraud_detector"    
    # Get the active model deployer
    model_deployer = MLFlowModelDeployer.get_active_model_deployer()
    
    service = model_deployer.find_model_server(
        pipeline_name="personal_fraud_detection",
        pipeline_step_name="mlflow_model_deployer_step",
    )
    
    if service and service[0]:
        print(
            f"The MLflow prediction server is running locally as a daemon "
            f"process and accepts inference requests at:\n"
            f"    {service[0].prediction_url}\n"
            f"To stop the service, re-run the same command and supply the "
            f"`--stop-service` argument."
        )
    else:
        print("No running service is found.")


if __name__ == "__main__":
    main()