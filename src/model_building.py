from abc import ABC, abstractmethod
from typing import Any
from enum import Enum
import os
import pandas as pd
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import PartialDependenceDisplay
from xgboost import XGBRegressor

from loguru import logger

class ModelType(Enum):
    LOGISTIC_REGRESSION = "LogisticRegression"
    KNN = "KNN"
    SVM = "SVM"
    NAIVE_BAYES = "NaiveBayes"
    DECISION_TREE = "DecisionTree"
    RANDOM_FOREST = "RandomForest"
    GRADIENT_BOOST = "GradientBoost"
    XG_BOOST = "XGBOOST"

# Abstract Base class for Model Building Strategy
class ModelBuildingStrategy(ABC):
    @abstractmethod
    def build_and_train_model(self, X_train: pd.DataFrame, y_train: pd.Series) -> Any:
        """
        Abstract method to build and train a model.

        Parameters:
        X_train: pd.DataFrame : The training data features
        y_train: pd.Series : The Training data labels/target.

        Returns:
        Any Model instance: A trained scikit-learn model instance.
        """
        pass

# LOGISTIC REGRESSION STRATEGY
class LogisticRegressionStrategy(ModelBuildingStrategy):
    def __init__(self, solver='saga', max_iter=500, C=1.0, random_state=1):
        self.solver = solver
        self.max_iter = max_iter
        self.C = C
        self.random_state = random_state
        self.model = None  # Store the trained model
        self.X = None      # Store features for plotting
        self.y = None      # Store target for plotting

    def build_and_train_model(self, X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
        """
        Build and train a Logistic Regression model

        Parameters:
        X_train: pd.DataFrame : The training data features
        y_train: pd.Series : The Training data labels/target.

        Returns:
        Pipeline: A scikit-learn pipeline with trained logistic regression model
        """
        self._validate_inputs(X_train, y_train)
        self.X = X_train  # Save features for later use
        self.y = y_train   # Save target for later use

        logger.info("Initializing Logistic Regression Model with scaling")

        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(solver=self.solver, max_iter=self.max_iter, C=self.C, random_state=self.random_state)),
        ])
        self.model = pipeline 

        logger.info("Training Logistic Regression Model.")
        pipeline.fit(X_train, y_train)
        
        logger.info("Model Training completed")

        return pipeline

    def _validate_inputs(self, X_train, y_train):
        if not isinstance(X_train, pd.DataFrame):
            raise TypeError("X_train must be a pandas DataFrame")
        if not isinstance(y_train, pd.Series):
            raise TypeError("y_train must be a pandas Series")


# KNN STRATEGY
class KNNStrategy(ModelBuildingStrategy):
    def __init__(self, n_neighbors=5, weights='uniform', algorithm='auto'):
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.algorithm = algorithm
        self.model = None  # Store the trained model
        self.X = None      # Store features for plotting
        self.y = None      # Store target for plotting

    def build_and_train_model(self, X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
        self._validate_inputs(X_train, y_train)
        self.X = X_train  # Save features for later use
        self.y = y_train   # Save target for later use

        logger.info("Initializing KNN Model with scaling")
        
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(n_neighbors=self.n_neighbors, weights=self.weights, algorithm=self.algorithm)),
        ])
        self.model = pipeline

        logger.info("Training KNN Model.")
        pipeline.fit(X_train, y_train)
        logger.info("Model Training completed")
        
        return pipeline

    def _validate_inputs(self, X_train, y_train):
        if not isinstance(X_train, pd.DataFrame):
            raise TypeError("X_train must be a pandas DataFrame")
        if not isinstance(y_train, pd.Series):
            raise TypeError("y_train must be a pandas Series")


# SVM STRATEGY
class SVMStrategy(ModelBuildingStrategy):
    def __init__(self, kernel='rbf', C=1.0, gamma='scale', max_iter=1000):
        self.kernel = kernel
        self.C = C
        self.gamma = gamma
        self.max_iter = max_iter
        self.model = None  # Store the trained model
        self.X = None      # Store features for plotting
        self.y = None      # Store target for plotting

    def build_and_train_model(self, X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
        self._validate_inputs(X_train, y_train)
        self.X = X_train  # Save features for later use
        self.y = y_train   # Save target for later use

        logger.info("Initializing SVM Model with scaling")
        
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(kernel=self.kernel, C=self.C, gamma=self.gamma, max_iter=self.max_iter)),
        ])

        self.model = pipeline
        
        logger.info("Training SVM Model.")
        pipeline.fit(X_train, y_train)
        
        logger.info("Model Training completed")
        
        return pipeline

    def _validate_inputs(self, X_train, y_train):
        if not isinstance(X_train, pd.DataFrame):
            raise TypeError("X_train must be a pandas DataFrame")
        if not isinstance(y_train, pd.Series):
            raise TypeError("y_train must be a pandas Series")
    
    
# NAIVE BAYES STRATEGY
class NaiveBayesStrategy(ModelBuildingStrategy):
    def __init__(self, var_smoothing=1e-9):
        self.var_smoothing = var_smoothing
        self.model = None  # Store the trained model
        self.X = None      # Store features for plotting
        self.y = None      # Store target for plotting

    def build_and_train_model(self, X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
        self._validate_inputs(X_train, y_train)
        self.X = X_train  # Save features for later use
        self.y = y_train   # Save target for later use

        logger.info("Initializing Naive Bayes Model")
        
        pipeline = Pipeline([
            ("model", GaussianNB(var_smoothing=self.var_smoothing)),
        ])

        self.model = pipeline
        
        logger.info("Training Naive Bayes Model.")
        pipeline.fit(X_train, y_train)
        
        logger.info("Model Training completed")
        
        return pipeline

    def _validate_inputs(self, X_train, y_train):
        if not isinstance(X_train, pd.DataFrame):
            raise TypeError("X_train must be a pandas DataFrame")
        if not isinstance(y_train, pd.Series):
            raise TypeError("y_train must be a pandas Series")


# DECISION TREE STRATEGY
class DecisionTreeStrategy(ModelBuildingStrategy):
    def __init__(self, max_depth=None, min_samples_split=2, criterion='gini'):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.criterion = criterion
        self.model = None  # Store the trained model
        self.X = None      # Store features for plotting
        self.y = None      # Store target for plotting

    def build_and_train_model(self, X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
        self._validate_inputs(X_train, y_train)
        self.X = X_train  # Save features for later use
        self.y = y_train   # Save target for later use

        logger.info("Initializing Decision Tree Model")
        
        pipeline = Pipeline([
            ("model", DecisionTreeClassifier(max_depth=self.max_depth, min_samples_split=self.min_samples_split, criterion=self.criterion)),
        ])

        self.model = pipeline # store the saved model

        logger.info("Training Decision Tree Model.")
        pipeline.fit(X_train, y_train)
        logger.info("Model Training completed")
        
        return pipeline

    def _validate_inputs(self, X_train, y_train):
        if not isinstance(X_train, pd.DataFrame):
            raise TypeError("X_train must be a pandas DataFrame")
        if not isinstance(y_train, pd.Series):
            raise TypeError("y_train must be a pandas Series")


# RANDOM FOREST STRATEGY
class RandomForestStrategy(ModelBuildingStrategy):
    def __init__(self, n_estimators=100, max_depth=None, min_samples_split=2):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.model = None  # Store the trained model
        self.X = None      # Store features for plotting
        self.y = None      # Store target for plotting


    def build_and_train_model(self, X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
        self._validate_inputs(X_train, y_train)
        self.X = X_train  # Save features for later use
        self.y = y_train   # Save target for later use

        logger.info("Initializing Random Forest Model")
        
        pipeline = Pipeline([
            ("model", RandomForestClassifier(n_estimators=self.n_estimators, max_depth=self.max_depth, min_samples_split=self.min_samples_split)),
        ])
        self.model = pipeline  # Store the trained model

        logger.info("Training Random Forest Model.")
        pipeline.fit(X_train, y_train)
        logger.info("Model Training completed")
        
        return pipeline

    def _validate_inputs(self, X_train, y_train):
        if not isinstance(X_train, pd.DataFrame):
            raise TypeError("X_train must be a pandas DataFrame")
        if not isinstance(y_train, pd.Series):
            raise TypeError("y_train must be a pandas Series")


# GRADIENT BOOSTING STRATEGY
class GradientBoostingStrategy(ModelBuildingStrategy):
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth

    def build_and_train_model(self, X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
        self._validate_inputs(X_train, y_train)
        
        logger.info("Initializing Gradient Boosting Model")
        
        pipeline = Pipeline([
            ("model", GradientBoostingClassifier(n_estimators=self.n_estimators, learning_rate=self.learning_rate, max_depth=self.max_depth)),
        ])
        
        logger.info("Training Gradient Boosting Model.")
        pipeline.fit(X_train, y_train)
        
        logger.info("Model Training completed")
        
        return pipeline

    def _validate_inputs(self, X_train, y_train):
        if not isinstance(X_train, pd.DataFrame):
            raise TypeError("X_train must be a pandas DataFrame")
        if not isinstance(y_train, pd.Series):
            raise TypeError("y_train must be a pandas Series")


# XGBOOST STRATEGY
class XGBoostingStrategy(ModelBuildingStrategy):
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth

    def build_and_train_model(self, X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
        self._validate_inputs(X_train, y_train)
        
        logger.info("Initializing Gradient Boosting Model")
        
        pipeline = Pipeline([
            ("model", GradientBoostingClassifier(n_estimators=self.n_estimators, learning_rate=self.learning_rate, max_depth=self.max_depth)),
        ])
        
        logger.info("Training Gradient Boosting Model.")
        pipeline.fit(X_train, y_train)
        
        logger.info("Model Training completed")
        
        return pipeline

    def _validate_inputs(self, X_train, y_train):
        if not isinstance(X_train, pd.DataFrame):
            raise TypeError("X_train must be a pandas DataFrame")
        if not isinstance(y_train, pd.Series):
            raise TypeError("y_train must be a pandas Series")


# CONTEXT CLASS for MODEL BUILDING
class ModelBuilder:
    def __init__(self, strategy: ModelBuildingStrategy):
        """
        Initializes the ModelBuilder with a specific model building strategy.

        Parameters:
        strategy (ModelBuildingStrategy): The strategy to be used for model building.
        """
        self._strategy = strategy

    def set_strategy(self, strategy: ModelBuildingStrategy):
        """
        Sets a new strategy for the ModelBuilder.

        Parameters:
        strategy (ModelBuildingStrategy): The new strategy to be used for model building.
        """
        logger.info("Switching model building strategy.")
        self._strategy = strategy

    def build_model(self, X_train: pd.DataFrame, y_train: pd.Series) -> Any:
        """
        Executes the model building and training using the current strategy.

        Parameters:
        X_train (pd.DataFrame): The training data features.
        y_train (pd.Series): The training data labels/target.

        Returns:
        Any: A trained scikit-learn model instance.
        """
        logger.info("Building and training the model using the selected strategy.")
        return self._strategy.build_and_train_model(X_train, y_train)

    def generate_visualizations(self):
       """
       Generates all visualizations for the current strategy.
       
       This method calls the generate_all_visualizations method of the current strategy,
       passing the necessary data (model) to create the visualizations.
       
       Raises:
       ValueError: If the model hasn't been trained yet.
       """
       if self._strategy.model is None or self._strategy.X is None or self._strategy.y is None:
           raise ValueError("Model has not been trained yet. Call build_model first.")
       
       logger.info("Generating visualizations for the current strategy.")
       self._strategy.generate_all_visualizations()
