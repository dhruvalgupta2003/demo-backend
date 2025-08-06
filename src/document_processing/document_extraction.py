from abc import ABC, abstractmethod
from pathlib import Path
import shutil
from typing import Dict, List, Optional
import os
from loguru import logger
import pandas as pd
from llama_parse import LlamaParse
from llama_index.core import SimpleDirectoryReader
import docx
import nest_asyncio

class DocumentExtractor(ABC):
    """Abstract base class for document extraction"""
    
    @abstractmethod
    def extract_content(self, file_path: Path, output_dir: Path) -> Optional[Path]:
        """Extract content from a document"""
        pass
    
    @abstractmethod
    def supports_format(self, file_extension: str) -> bool:
        """Check if the extractor supports the given file format"""
        pass

class PDFExtractor(DocumentExtractor):
    """Extractor for PDF documents"""
    
    def __init__(self):
        nest_asyncio.apply()
        self.parser = LlamaParse(result_type="markdown")
    
    def supports_format(self, file_extension: str) -> bool:
        return file_extension.lower() == '.pdf'
    
    def extract_content(self, file_path: Path, output_dir: Path) -> Optional[Path]:
        try:
            logger.info(f"Extracting content from PDF: {file_path}")
            
            file_extractor = {".pdf": self.parser}
            documents = SimpleDirectoryReader(
                input_files=[str(file_path)],
                file_extractor=file_extractor
            ).load_data()
            
            output_path = output_dir / f"{file_path.stem}_extracted.txt"
            
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(documents[0].text)
            
            logger.success(f"Successfully extracted content to {output_path}")
            return output_path
            
        except Exception as e:
            logger.error(f"Error extracting PDF content: {str(e)}")
            return None

class ExcelExtractor(DocumentExtractor):
    """Extractor for Excel documents"""
    
    def supports_format(self, file_extension: str) -> bool:
        return file_extension.lower() in ['.xlsx', '.xls']
    
    def extract_content(self, file_path: Path, output_dir: Path) -> Optional[Path]:
        try:
            logger.info(f"Extracting content from Excel: {file_path}")
            
            # Read all sheets
            excel_file = pd.ExcelFile(file_path)
            output_path = output_dir / f"{file_path.stem}_extracted.txt"
            
            with open(output_path, 'w', encoding='utf-8') as f:
                for sheet_name in excel_file.sheet_names:
                    df = pd.read_excel(file_path, sheet_name=sheet_name)
                    f.write(f"\n=== Sheet: {sheet_name} ===\n\n")
                    f.write(df.to_string())
                    f.write("\n\n")
            
            logger.success(f"Successfully extracted content to {output_path}")
            return output_path
            
        except Exception as e:
            logger.error(f"Error extracting Excel content: {str(e)}")
            return None

class WordExtractor(DocumentExtractor):
    """Extractor for Word documents"""
    
    def supports_format(self, file_extension: str) -> bool:
        return file_extension.lower() in ['.docx', '.doc']
    
    def extract_content(self, file_path: Path, output_dir: Path) -> Optional[Path]:
        try:
            logger.info(f"Extracting content from Word document: {file_path}")
            
            doc = docx.Document(file_path)
            output_path = output_dir / f"{file_path.stem}_extracted.txt"
            
            with open(output_path, 'w', encoding='utf-8') as f:
                for paragraph in doc.paragraphs:
                    f.write(paragraph.text + '\n')
                
                # Extract tables if present
                for table in doc.tables:
                    f.write('\n=== Table Content ===\n')
                    for row in table.rows:
                        row_text = [cell.text for cell in row.cells]
                        f.write(' | '.join(row_text) + '\n')
            
            logger.success(f"Successfully extracted content to {output_path}")
            return output_path
            
        except Exception as e:
            logger.error(f"Error extracting Word content: {str(e)}")
            return None

class DocumentExtractorFactory:
    """Factory class for creating document extractors"""
    
    def __init__(self):
        self.extractors = [
            PDFExtractor(),
            ExcelExtractor(),
            WordExtractor()
        ]
    
    def get_extractor(self, file_extension: str) -> Optional[DocumentExtractor]:
        """Get the appropriate extractor for the file extension"""
        for extractor in self.extractors:
            if extractor.supports_format(file_extension):
                return extractor
        return None

class ContentExtractor:
    """Main class for handling document content extraction"""
    
    def __init__(self, extractor_factory: DocumentExtractorFactory):
        self.extractor_factory = extractor_factory
    
    def extract_documents(self, input_directory: str, output_directory: str) -> List[Path]:
        """
        Extract content from all supported documents in the input directory
        
        Args:
            input_directory (str): Input directory containing documents
            output_directory (str): Output directory for extracted content
            
        Returns:
            List[Path]: List of paths to output files
        """
        input_dir = Path(input_directory)
        output_dir = Path(output_directory)
        output_dir.mkdir(parents=True, exist_ok=True)
        # Clear the output directory before processing
        logger.info(f"Clearing output directory: {output_dir}")
        try:
            if output_dir.exists() and output_dir.is_dir():  # Ensure it is a directory
                for item in output_dir.iterdir():  # Now this should work
                    if item.is_file():
                        item.unlink()  # Remove files
                    elif item.is_dir():
                        shutil.rmtree(item)  # Remove directories and their contents
                logger.info("Output directory cleared successfully")
            else:
                logger.warning(f"Output directory does not exist or is not a directory: {output_dir}")
        except Exception as e:
            logger.error(f"Error clearing output directory: {str(e)}")
        extracted_files = []
        
        # Process all files in input directory
        for file_path in input_dir.iterdir():
            if file_path.is_file():
                extractor = self.extractor_factory.get_extractor(file_path.suffix)
                
                if extractor:
                    try:
                        logger.info(f"Processing file: {file_path}")
                        output_path = extractor.extract_content(file_path, output_dir)
                        if output_path:
                            extracted_files.append(output_path)
                    except Exception as e:
                        logger.error(f"Error processing {file_path}: {str(e)}")
                else:
                    logger.warning(f"No extractor found for file: {file_path}")
        
        return extracted_files