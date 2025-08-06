import click
from pipelines.business_loan.business_fraud_type_classification import business_fraud_type_classification
from pipelines.business_loan.business_loan_approval_prediction import business_loan_approval_prediction
from pipelines.business_loan.business_fraud_detection import business_fraud_detection
from loguru import logger

def run_business_loan_all_pipelines():
    """
    Run the ALL Business Loan ML Pipelines.
    """
    # 1.
    # Run the BFD pipeline
    logger.info('Starting the Business Fraud Detection Pipeline.')
    run = business_fraud_detection()
    logger.info('Business Fraud Detection Pipeline run completed successfully !.')

    # 2.
    logger.info('Starting the Business Fraud Type Classification Pipeline.')
    # Run the BFTC pipeline
    run = business_fraud_type_classification()
    logger.info('Business Fraud Type Classification Pipeline run completed successfully !.')

    # 3.
    logger.info('Starting the Business Loan Approval Prediction Pipeline.')
    # Run the BLAP pipeline
    run = business_loan_approval_prediction()
    logger.info('Business Loan Approval Prediction Pipeline run completed successfully !.')

    

if __name__ == "__main__":
    run_business_loan_all_pipelines()