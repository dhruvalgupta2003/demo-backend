from typing import Annotated, Any
import mlflow
from sklearn.preprocessing import OneHotEncoder
from src.model_building import (
    LogisticRegressionStrategy, DecisionTreeStrategy,
    RandomForestStrategy, SVMStrategy, GradientBoostingStrategy, 
    NaiveBayesStrategy, KNNStrategy,ModelBuilder,XGBoostingStrategy,ModelType
)
from loguru import logger
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from zenml import ArtifactConfig, step
from zenml.client import Client
from zenml import Model

# Get the active experiment tracker from zenML
experiment_tracker = Client().active_stack.experiment_tracker

model = Model(
    name="personal_loan_fraud_detector",
    version=None,
    license="Apache 2.0",
    description="Personal Loan Fraud Detection Model.",
)

@step(enable_cache=False, experiment_tracker=experiment_tracker.name, model=model)
def model_building_step(X_train: pd.DataFrame, y_train: pd.Series, ml_model: Any) -> Annotated[Pipeline, ArtifactConfig(name='sklearn_pipeline', is_model_artifact=True)]:
    """
    Builds and trains a classification/regression model using scikit-learn wrapped in a pipeline.

    Parameters:
    X_train (pd.DataFrame): The training data features.
    y_train (pd.Series): The training data labels/target.

    Returns:
    Pipeline: The trained scikit-learn pipeline including preprocessing and the model.
    """
    # Ensure the inputs are of the correct type
    if not isinstance(X_train, pd.DataFrame):
        raise TypeError("X_train must be a pandas DataFrame.")
    if not isinstance(y_train, pd.Series):
        raise TypeError("y_train must be a pandas Series.")
    # Convert string to ModelType if necessary
    if isinstance(ml_model, str):
        try:
            ml_model = ModelType(ml_model)
        except ValueError:
            raise ValueError(f"Invalid model type: {ml_model}. Must be one of {', '.join([e.value for e in ModelType])}")
    
    if not isinstance(ml_model, ModelType):
        raise TypeError("ml_model must be a string or ModelType enum.")
    
    logger.info(f"Selected model type: {ml_model.value}")

    # Identify categorical and numerical columns
    categorical_cols = X_train.select_dtypes(include=["object", "category"]).columns
    numerical_cols = X_train.select_dtypes(exclude=["object", "category"]).columns
    
    logger.info(X_train.isnull().sum())
    logger.info(X_train.info())
    logger.info(y_train.info())
    # Remove any rows with NaN values
    # X_train = X_train.dropna(axis=0)
    # y_train = y_train[X_train.index]
    
    logger.info(f"Categorical columns: {categorical_cols.tolist()}")
    logger.info(f"Numerical columns: {numerical_cols.tolist()}")

    # Define preprocessing for categorical and numerical features
    numerical_transformer = SimpleImputer(strategy="mean")
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    # Bundle preprocessing for numerical and categorical data
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_transformer, numerical_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )

    # Select model based on input parameter
    model_strategies = {
        ModelType.LOGISTIC_REGRESSION: LogisticRegressionStrategy(),
        ModelType.KNN: KNNStrategy(),
        ModelType.NAIVE_BAYES: NaiveBayesStrategy(),
        ModelType.SVM: SVMStrategy(),
        ModelType.DECISION_TREE: DecisionTreeStrategy(),
        ModelType.RANDOM_FOREST: RandomForestStrategy(),
        ModelType.GRADIENT_BOOST: GradientBoostingStrategy(),
        ModelType.XG_BOOST: XGBoostingStrategy(),
    }
    model_strategy = model_strategies.get(ml_model)
    
    if model_strategy is None:
        raise ValueError(f"Model {ml_model} is not supported.")

    model_builder = ModelBuilder(model_strategy)

    # Define the model training pipeline
    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", model_builder.build_model(X_train,y_train))])

    # start an MLFlow run to log the model training process
    if not mlflow.active_run():
        mlflow.active_run() # start a new mlflow run if there's isn't one active

    try:
        # Enable autologging for scikit-learn to automatically capture model metrics, parameters, and artifacts
        mlflow.sklearn.autolog()
        
        logger.info(f'Building and Training the {ml_model} model')
        pipeline.fit(X_train, y_train)
        logger.info("Model training completed.")

        # Log the columns that the model expects
        onehot_encoder = (
            pipeline.named_steps["preprocessor"].transformers_[1][1].named_steps["onehot"]
        )
        onehot_encoder.fit(X_train[categorical_cols])
        expected_columns = numerical_cols.tolist() + list(
            onehot_encoder.get_feature_names_out(categorical_cols)
        )
        logger.info(f"Model expects the following columns: {expected_columns}")
        logger.info(f"{ml_model} Model Build Successfully....")
    except Exception as e:
        logger.error(f"Error during model training {e}")
        raise e
    
    finally:
        # End the MLFlow run
        mlflow.end_run()

    return pipeline
