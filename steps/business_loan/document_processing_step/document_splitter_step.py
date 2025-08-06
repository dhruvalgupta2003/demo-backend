from zenml import step
from loguru import logger
from pathlib import Path
import sys
from typing import Optional
import os
from dotenv import load_dotenv
from src.document_processing.document_splitter import DocumentProcessorFactory, DocumentSplitter
# add project to root
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.append(project_root)

load_dotenv()

@step
def document_splitter_step(
    input_directory: str,
    output_directory: str = os.path.join(os.environ.get('BASE_DIR'), "data", "document_splits")
) -> Optional[str]:
    """
    Step to split documents into smaller parts.
    
    Args:
        input_directory (str): Path to the input file directory
        output_directory (str): Directory to save split files
        
    Returns:
        str: split documents directory path
    """
    try:
        # Validate input directory
        if not os.path.exists(input_directory):
            raise FileNotFoundError(f"Input file directory not found: {input_directory}")
        
        # create a document splitter
        # processor that will identify the document type
        processor = DocumentProcessorFactory()
        # splitter
        splitter = DocumentSplitter(processor)
        
        # process all documents
        output_files = splitter.split_latest_document(input_directory, output_directory)
        
        if not output_files:
            logger.warning("No files were processed")
            return None
        
        logger.info(f"Succesfully processed {len(output_files)} files")
        logger.info(f"Output files saved in {output_directory}")
        
        return output_directory
    
    except Exception as e:
        logger.error(f"Error splitting document: {str(e)}")
        return None

if __name__ == "__main__":
    split_files = document_splitter_step(
        input_directory=os.path.join(os.environ.get('BASE_DIR'), 'data/uploads')
    )
    print(f"Split document paths: {split_files}")