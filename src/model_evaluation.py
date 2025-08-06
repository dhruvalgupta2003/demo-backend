from abc import ABC, abstractmethod
from typing import Any

import pandas as pd
from sklearn.metrics import mean_squared_error, accuracy_score, precision_score, recall_score, f1_score,r2_score

from loguru import logger

# Abstract Class for Model Evaluation Strategy
class ModelEvaluationStrategy(ABC):
    @abstractmethod
    def evaluate_model(self, model: Any, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
        """
        Abstract method to evaluate a model.

        Parameters:
        model (Any): The Trained model to evaluate.
        X_test (pd.DataFrame): The testing data features.
        y_test (pd.Series): The testing data labels/target.

        Returns:
        A dictionary containing evaluation metrics.
        """
        pass

# Concrete Strategy for Regression Model Evaluation
class RegressionModelEvaluationStrategy(ModelEvaluationStrategy):
    def evaluate_model(self, model: Any, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
        """
        Evaluates a regression model using R-squared and Mean Squared Error.

        Parameters:
        model (Any): The trained regression model to evaluate.
        X_test (pd.DataFrame): The testing data features.
        y_test (pd.Series): The testing data labels/target.

        Returns:
        dict: A dictionary containing Mean Squared Error and R2 Score.
        
        """
        logger.info("Predicting using the trained model.")
        y_pred = model.predict(X_test)

        logger.info("Calculating Evaluation metrics.")
        accuracy = accuracy_score(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        r2 =r2_score(y_test, y_pred)

        metrics = {"Mean Squared Error": mse, "R2 Score": r2, "Accuracy": accuracy,}
        logger.info(f"Model Evaluation metrics: {metrics}")
        return metrics

# Concrete Strategy for Decision Tree Model Evaluation Strategy
class ClassificationModelEvaluationStrategy(ModelEvaluationStrategy):
    """
    Evaluates a Classification model.

    Parameters:
    model (Any): The trained regression model to evaluate.
    X_test (pd.DataFrame): The testing data features.
    y_test (pd.Series): The testing data labels/target.

    Returns:
    dict: A dictionary containing Accuracy Score, Precision, Recall, F1-Score and Confusion Matrix.
    
    """
    def evaluate_model(self, model: Any, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
        logger.info("Predicting using the trained classification model.")
        y_pred = model.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        
        # Determine the number of unique classes in y_test
        unique_classes = len(set(y_test))
        
        # Set average based on the number of classes
        if unique_classes == 2:
            # Binary classification
            average = 'binary'
        else:
            # Multiclass classification
            average = 'macro'  # or 'micro', 'weighted' depending on your needs

        # Calculate metrics using the determined average
        precision = precision_score(y_test, y_pred, average=average)
        recall = recall_score(y_test, y_pred, average=average)
        f1 = f1_score(y_test, y_pred, average=average)   

        metrics = {
            "Accuracy": accuracy,
            "Mean Squared Error": mse,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1,
        }
        logger.info(f"Classification Model Evaluation metrics: {metrics}")
        return metrics
    

# Context Class for Model Evaluation
class ModelEvaluator:
    def __init__(self, strategy: ModelEvaluationStrategy):
        """
        Initializes the ModelEvaluator with a specific model evaluation strategy.

        Parameters:
        strategy (ModelEvaluationStrategy): The strategy to be used for model evaluation.
        """
        self._strategy = strategy

    def set_strategy(self, strategy: ModelEvaluationStrategy):
        """
        Sets a new strategy for the ModelEvaluator.

        Parameters:
        strategy (ModelEvaluationStrategy): The new strategy to be used for model evaluation.
        """
        logger.info("Switching model evaluation strategy.")
        self._strategy = strategy

    def evaluate(self, model: Any, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
        """
        Executes the model evaluation using the current strategy.

        Parameters:
        model (Any): The trained model to evaluate.
        X_test (pd.DataFrame): The testing data features.
        y_test (pd.Series): The testing data labels/target.

        Returns:
        dict: A dictionary containing evaluation metrics.
        """
        logger.info("Evaluating the model using the selected strategy.")
        return self._strategy.evaluate_model(model, X_test, y_test)