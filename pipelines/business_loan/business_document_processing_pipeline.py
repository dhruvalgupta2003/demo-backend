from pathlib import Path
import shutil
from zenml import pipeline
import os
from dotenv import load_dotenv
from loguru import logger
from steps.business_loan.document_processing_step.document_splitter_step import document_splitter_step
from steps.business_loan.document_processing_step.document_extraction_step import document_extraction_step
from steps.business_loan.document_processing_step.text_cleaning_step import text_cleaning_step
from steps.business_loan.document_processing_step.text_to_json_step import text_to_json_step
from steps.business_loan.document_processing_step.json_cleaning_step import json_cleaning_step
load_dotenv()

@pipeline(enable_cache=False)
def business_document_processing_pipeline():
    """
    Sequential document processing pipeline for business loan documents.
    """
    # Document mappings for all document types
    document_mappings = {
        "loan-application": 'data/uploads/loan_application',
        "balance-sheet": 'data/uploads/balance_sheet',
        "income-statement": 'data/uploads/income_statement',
        "cash-flow": 'data/uploads/cash_flow'
    }

    # clear the split directory first for new pipeline run
    base_dir = os.environ.get('BASE_DIR', '.')  # Default to current directory if BASE_DIR is not set
    split_dir = Path(base_dir) / 'data' / 'document_splits'  # Convert to Path object
    cleaned_text_dir = Path(base_dir) / 'data' / 'processed' / 'json'
    # Create the split directory if it doesn't exist
    split_dir.mkdir(parents=True, exist_ok=True)
    cleaned_text_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Clearing split directory: {split_dir}")
    try:
        if split_dir.exists() and split_dir.is_dir():  # Ensure it is a directory
            for item in split_dir.iterdir():  # Now this should work
                if item.is_file():
                    item.unlink()  # Remove files
                elif item.is_dir():
                    shutil.rmtree(item)  # Remove directories and their contents
            logger.info("split directory cleared successfully")
        else:
            logger.warning(f"split directory does not exist or is not a directory: {split_dir}")
    except Exception as e:
        logger.error(f"Error clearing split directory: {str(e)}")

    logger.info(f"Clearing cleaned_text directory: {cleaned_text_dir}")
    try:
        if cleaned_text_dir.exists() and cleaned_text_dir.is_dir():  # Ensure it is a directory
            for item in cleaned_text_dir.iterdir():  # Now this should work
                if item.is_file():
                    item.unlink()  # Remove files
                elif item.is_dir():
                    shutil.rmtree(item)  # Remove directories and their contents
            logger.info("cleaned_text directory cleared successfully")
        else:
            logger.warning(f"cleaned_text directory does not exist or is not a directory: {cleaned_text_dir}")
    except Exception as e:
        logger.error(f"Error clearing cleaned_text directory: {str(e)}")

    for document_type, document_path in document_mappings.items():
        logger.info(f"Processing document type: {document_type}")

        # 1. Split the PDF into individual pages
        documents_splits_dir = document_splitter_step(
            input_directory=os.path.join(os.environ.get('BASE_DIR'), document_path)
        )

    # 2. Extract text from the split PDF files
    extracted_text_dir = document_extraction_step(input_directory=documents_splits_dir)

    # 3. Clean the extracted text
    cleaned_text_dir = text_cleaning_step(extracted_files_dir=extracted_text_dir)

    # 4. Convert cleaned text to JSON
    json_path = text_to_json_step(input_directory=cleaned_text_dir)

    # 5. Clean the JSON
    json_cleaning_step(json_file_path=json_path,clean_directory_path=documents_splits_dir)
    
    # Convert the pipeline results to a serializable format
    # serializable_results = {
    #     'status': 'completed',
    #     'documents': {}
    # }
    # # process cleaned_json
    # if isinstance(cleaned_json, (dict,list)):
    #     serializable_results['documents'] = cleaned_json
    # elif isinstance(cleaned_json, str) and os.path.exists(cleaned_json):
    #     with open(cleaned_json, 'r') as f:
    #         serializable_results['documents'] = json.load(f)
    # else:
    #     serializable_results['documents'] = str(cleaned_json)

    # return serializable_results

if __name__ == "__main__":
    pipeline_instance = business_document_processing_pipeline()
    # pipeline_instance.run()
