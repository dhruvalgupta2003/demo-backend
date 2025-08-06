from typing import Tuple
import os
import pickle
from loguru import logger
import pandas as pd
from sklearn.pipeline import Pipeline
from src.model_evaluation import ModelEvaluator, RegressionModelEvaluationStrategy, ClassificationModelEvaluationStrategy
from zenml import step

@step(enable_cache=False)
def model_evaluation_step(
    trained_model: Pipeline, X_test:pd.DataFrame, y_test: pd.Series
) -> Tuple[dict, float]:
    """
    Evaluates the trained model using ModelEvaluator and RegressionModelEvaluationStrategy.

    Parameters:
    trained_model (Pipeline): The trained pipeline containing the model and preprocessing steps.
    X_test (pd.DataFrame): The test data features.
    y_test (pd.Series): The test data labels/target.

    Returns:
    dict: A dictionary containing evaluation metrics.
    """

    # Ensure the inputs are of the correct type
    if not isinstance(X_test, pd.DataFrame):
        raise TypeError("X_test must be a pandas DataFrame.")
    if not isinstance(y_test, pd.Series):
        raise TypeError("y_test must be a pandas Series.")

    logger.info("Applying the same preprocessing to the test data.")

    # Apply the preprocessing and model prediction
    X_test_processed = trained_model.named_steps["preprocessor"].transform(X_test)

    # Initialize the evaluator with the regression strategy
    evaluator = ModelEvaluator(strategy=ClassificationModelEvaluationStrategy())

    # Perform the evaluation
    evaluation_metrics = evaluator.evaluate(
        trained_model.named_steps["model"], X_test_processed, y_test
    )

    # Ensure that the evaluation metrics are returned as a dictionary
    if not isinstance(evaluation_metrics, dict):
        raise ValueError("Evaluation metrics must be returned as a dictionary.")
    mse = evaluation_metrics.get("Mean Squared Error", None)
    
    # Save the model
    MODEL_SAVE_PATH = os.path.join(os.environ.get('BASE_DIR'), 'models', 'personal_loan_models')
    os.makedirs(MODEL_SAVE_PATH, exist_ok=True)  # Ensure the directory exists
     
    # Access only the trained model part of the pipeline
    model_to_save = trained_model.named_steps["model"]
    
    # Save the model as a .pkl file
    model_file_path = os.path.join(MODEL_SAVE_PATH, 'personal_loan_fraud_detection_model.pkl')
    
    try:
        with open(model_file_path, 'wb') as f:
            pickle.dump(model_to_save, f)
        logger.info(f"Model saved successfully at {model_file_path}")
    except Exception as e:
        logger.error(f"Error saving model: {str(e)}")

    return evaluation_metrics, mse

    return evaluation_metrics, mse
