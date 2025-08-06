import json
from zenml import pipeline
import os
from dotenv import load_dotenv
from loguru import logger
from steps.personal_loan.document_processing_step.document_splitter_step import document_splitter_step
from steps.personal_loan.document_processing_step.document_extraction_step import document_extraction_step
from steps.personal_loan.document_processing_step.text_cleaning_step import text_cleaning_step
from steps.personal_loan.document_processing_step.text_to_json_step import text_to_json_step
from steps.personal_loan.document_processing_step.json_cleaning_step import json_cleaning_step
load_dotenv()

@pipeline(enable_cache=False)
def personal_document_processing_pipeline():
    """
    Sequential document processing pipeline for personal loan documents.
    """
    # Document mappings for all document types
    document_mappings = {
        "loan-application": 'data/uploads/loan_application',
        "income-receipts": 'data/uploads/income_receipts',
        "bank-statements": 'data/uploads/bank_statements',
        "tax-returns": 'data/uploads/tax_returns'
    }

    json_results = {}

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
    cleaned_json = json_cleaning_step(json_file_path=json_path,clean_directory_path=documents_splits_dir)

if __name__ == "__main__":
    pipeline_instance = personal_document_processing_pipeline()