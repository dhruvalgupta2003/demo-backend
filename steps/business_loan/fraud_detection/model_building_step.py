from typing import Annotated, Any
import mlflow
from sklearn.preprocessing import OneHotEncoder
from src.model_building import (
    LogisticRegressionStrategy, DecisionTreeStrategy,
    RandomForestStrategy, SVMStrategy, GradientBoostingStrategy, 
    NaiveBayesStrategy, KNNStrategy, ModelBuilder, XGBoostingStrategy, ModelType
)
from loguru import logger
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from zenml import ArtifactConfig, step
from zenml.client import Client
from zenml import Model

# Get the active experiment tracker from ZenML
experiment_tracker = Client().active_stack.experiment_tracker

model = Model(
    name="business_loan_fraud_detector",
    version=None,
    license="Apache 2.0",
    description="Business Loan Fraud Detection Model.",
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

    # Handle missing values in the input data before pipeline processing
    X_train = X_train.fillna(value={'categorical_column': 'missing_value', 'numerical_column': X_train.mean()})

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
    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", model_builder.build_model(X_train, y_train))])

    # Start an MLFlow run if there isn't one active
    if not mlflow.active_run():
        mlflow.start_run()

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
