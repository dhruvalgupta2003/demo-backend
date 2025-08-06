from typing import Optional
import mlflow
from sklearn.pipeline import Pipeline
from zenml import get_step_context, pipeline, step
from zenml.integrations.mlflow.steps import mlflow_model_deployer_step
from zenml.integrations.mlflow.model_deployers.mlflow_model_deployer import (
    MLFlowModelDeployer,
    MLFlowDeploymentConfig,
)
from zenml.integrations.mlflow.mlflow_utils import get_tracking_uri
from loguru import logger
from dotenv import load_dotenv,set_key

# Load existing environment variables
load_dotenv()

@step
def model_logging_step(trained_model: Pipeline):
    """
    Step to train the model and log it to MLflow.
    Returns:
        str: The model URI in MLflow
    """
    # Train the model    
    # Get the pipeline context for naming
    run_name = "business_fraud_type_classification"
    
    # Set up MLflow experiment
    mlflow.set_experiment(run_name)
    
    # Log the model
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.sklearn.log_model(
            sk_model=trained_model,
            artifact_path="model",
            registered_model_name="business_loan_fraud_type_classifier"
        )
        model_uri = f"runs:/{run.info.run_id}/model"
        # Path to .env file
        env_path = ".env"
        
        # Set the MODEL_URI in the .env file
        set_key(env_path,'MODEL_URI',model_uri)
        
        with open("model_config.txt", "w") as f:
            f.write(model_uri)
        logger.info(f"Model logged to MLflow with URI: {model_uri}")
        
    return model_uri