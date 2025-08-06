import pandas as pd
from zenml import step
from src.data_ingestion import DataIngestorFactory

@step
def data_ingestion_step(file_path: str) -> pd.DataFrame:
    """
    Ingest data from ZIP file using appropriate DataIngestor
    Args: file_path ( str ): Path of file
    """
    # Determine the file extension
    file_extension = ".csv"
    
    # Get the appropriate DataIngestor
    data_ingestor = DataIngestorFactory.get_data_ingestor(file_extension)

    # Ingest the data adn laod it into a DataFrame
    df = data_ingestor.ingest(file_path)
    return df

if __name__ == "__main__":
    data_ingestion_step('/home/innobit/Desktop/work/Loan_APP/Backend/data/raw/business_loan_application_data_20241105_142336.csv')