import pandas as pd

from src.outlier_detection import OutlierDetector, IQROutlierDetection
from zenml import step

from loguru import logger


@step
def outlier_detection_step(df: pd.DataFrame) -> pd.DataFrame:
    """Detects and cap outliers using OutlierDetector."""
    logger.info(f"Starting outlier detection step with DataFrame of shape: {df.shape}")

    if df is None:
        logger.error("Recieved a NoneType DataFrame")
        raise ValueError("Input df must be a non-null pandas DataFrame")
    
    if not isinstance(df, pd.DataFrame):
        logger.error(f"Expected pandas dataframe, got {type(df)} instead.")
        raise ValueError("Input df muse be a pandas dataframe")
     
    # Ensure only numeric columns are passed
    df_numeric = df.select_dtypes(include=[int, float] )

    outlier_detector = OutlierDetector(IQROutlierDetection())
    # outliers = outlier_detector.detect_outliers(df_numeric) 
    df_cleaned = outlier_detector.handle_outliers(df_numeric,method="cap")
    return df_cleaned