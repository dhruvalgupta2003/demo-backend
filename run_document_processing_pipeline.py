from pipelines.business_loan.business_document_processing_pipeline import business_document_processing_pipeline
from loguru import logger

def main():
    """
    Run the ML Pipeline.
    """
    logger.info('Starting the Business Loan Document Processing Pipeline.')
    # Run the pipeline
    run = business_document_processing_pipeline()
    logger.info('Business Loan Document Processing Pipeline run completed successfully !.')

    

if __name__ == "__main__":
    main()