import os
from pathlib import Path
from typing import List, Dict, Any, Optional
from llama_parse import LlamaParse
from zenml import step
from loguru import logger
from dotenv import load_dotenv
from src.document_processing.document_extraction import DocumentExtractorFactory,ContentExtractor

load_dotenv()

@step
def document_extraction_step(input_directory: str, output_directory: str = os.path.join(os.environ.get('BASE_DIR'),'data','extracted_text_files')) -> Optional[str]:
    """
        Step to extract text from various document types.
        Args:
            input_directory (str): Directory containing input documents
            output_directory (str): Directory to save extracted content
            
        Returns:
            Optional[str]: Path to output directory if successful, None otherwise
    """
    #

    # Create the output directory if it doesn't exist
    Path(output_directory).mkdir(parents=True, exist_ok=True)

    try:
        if not os.path.exists(input_directory):
            raise FileNotFoundError(f"Input directory not found: {input_directory}")
        
        # create extractors
        processor = DocumentExtractorFactory()
        extractor = ContentExtractor(processor)
        
        # process all documents
        extracted_files = extractor.extract_documents(input_directory, output_directory)
        
        if not extracted_files:
            logger.warning("No files were processed")
            return None
        
        logger.success(f"Successfully processed {len(extracted_files)} files")
        logger.info(f"Extracted content saved in: {output_directory}")
        
        return output_directory
    except Exception as e:
        logger.error(f"Error extracting document content: {e}")
        return None

# if __name__ == "__main__":
#     response = document_extraction_step(input_directory='/home/innobit/Desktop/work/Loan_APP/Backend/data/split_pdfs')
#     print(response)