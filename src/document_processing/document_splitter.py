from abc import ABC, abstractmethod
import shutil
from typing import List, Optional
from pathlib import Path
import os
from PyPDF2 import PdfWriter, PdfReader
import pandas as pd
import docx
from loguru import logger

class DocumentProcessor(ABC):
    """Abstract base class for document processing"""
    
    @abstractmethod
    def split_document(self, file_path: Path, output_dir: Path) -> List[Path]:
        """Split a document into individual pages/sheets"""
        pass
    
    @abstractmethod
    def supports_format(self, file_extension: str) -> bool:
        """Check if the processor supports the given file format"""
        pass

class PDFProcessor(DocumentProcessor):
    """Processor for PDF documents"""
    
    def supports_format(self, file_extension: str) -> bool:
        return file_extension.lower() == '.pdf'
    
    def split_document(self, file_path: Path, output_dir: Path) -> List[Path]:
        output_files = []
        
        with open(file_path, 'rb') as file:
            input_pdf = PdfReader(file)
            total_pages = len(input_pdf.pages)
            
            if total_pages == 0:
                raise ValueError("Input PDF has no pages")
            
            logger.info(f"Processing PDF with {total_pages} pages")
            
            for page_num in range(total_pages):
                output = PdfWriter()
                output.add_page(input_pdf.pages[page_num])
                
                output_filename = f"{file_path.stem}-page{page_num + 1}.pdf"
                output_path = output_dir / output_filename
                
                with open(output_path, "wb") as output_stream:
                    output.write(output_stream)
                
                output_files.append(output_path)
                logger.debug(f"Created: {output_filename}")
        
        return output_files

class ExcelProcessor(DocumentProcessor):
    """Processor for Excel documents"""
    
    def supports_format(self, file_extension: str) -> bool:
        return file_extension.lower() in ['.xlsx', '.xls']
    
    def split_document(self, file_path: Path, output_dir: Path) -> List[Path]:
        output_files = []
        
        # Read Excel file
        excel_file = pd.ExcelFile(file_path)
        sheet_names = excel_file.sheet_names
        
        logger.info(f"Processing Excel with {len(sheet_names)} sheets")
        
        # Split each sheet into a separate file
        for sheet_name in sheet_names:
            df = pd.read_excel(file_path, sheet_name=sheet_name)
            output_filename = f"{file_path.stem}-{sheet_name}.xlsx"
            output_path = output_dir / output_filename
            
            df.to_excel(output_path, index=False)
            output_files.append(output_path)
            logger.debug(f"Created: {output_filename}")
        
        return output_files

class WordProcessor(DocumentProcessor):
    """Processor for Word documents"""
    
    def supports_format(self, file_extension: str) -> bool:
        return file_extension.lower() in ['.docx', '.doc']
    
    def split_document(self, file_path: Path, output_dir: Path) -> List[Path]:
        output_files = []
        
        doc = docx.Document(file_path)
        total_paragraphs = len(doc.paragraphs)
        
        # Split into chunks of paragraphs (e.g., 10 paragraphs per file)
        chunk_size = 10
        
        logger.info(f"Processing Word document with {total_paragraphs} paragraphs")
        
        for i in range(0, total_paragraphs, chunk_size):
            new_doc = docx.Document()
            
            # Add paragraphs to new document
            for para in doc.paragraphs[i:i + chunk_size]:
                new_doc.add_paragraph(para.text)
            
            output_filename = f"{file_path.stem}-part{(i // chunk_size) + 1}.docx"
            output_path = output_dir / output_filename
            
            new_doc.save(output_path)
            output_files.append(output_path)
            logger.debug(f"Created: {output_filename}")
        
        return output_files

class DocumentProcessorFactory:
    """Factory class for creating document processors"""
    
    def __init__(self):
        self.processors = [
            PDFProcessor(),
            ExcelProcessor(),
            WordProcessor()
        ]
    
    def get_processor(self, file_extension: str) -> Optional[DocumentProcessor]:
        """Get the appropriate processor for the file extension"""
        for processor in self.processors:
            if processor.supports_format(file_extension):
                return processor
        return None

class DocumentSplitter:
    """Main class for handling document splitting"""
    
    def __init__(self, processor_factory: DocumentProcessorFactory):
        self.processor_factory = processor_factory
    
    def get_latest_file(self, directory: Path) -> Optional[Path]:
        """
        Get the most recently modified file from the directory that has a supported format
        
        Args:
            directory (Path): Directory to search for files
            
        Returns:
            Optional[Path]: Path to the latest file, or None if no supported files found
        """
        latest_file = None
        latest_time = 0
        
        for file_path in directory.iterdir():
            if file_path.is_file() and self.processor_factory.get_processor(file_path.suffix):
                file_time = file_path.stat().st_mtime
                if file_time > latest_time:
                    latest_time = file_time
                    latest_file = file_path
        
        return latest_file
    
    def split_latest_document(self, input_directory: str, output_directory: str) -> List[Path]:
        """
        Split only the most recently modified supported document in the input directory
        
        Args:
            input_directory (str): Input directory containing documents
            output_directory (str): Output directory for split files
            
        Returns:
            List[Path]: List of paths to output files
        """
        input_dir = Path(input_directory)
        output_dir = Path(output_directory)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        latest_file = self.get_latest_file(input_dir)
        
        if not latest_file:
            logger.warning("No supported files found in the input directory")
            return []
        
        logger.info(f"Processing latest file: {latest_file}")
        processor = self.processor_factory.get_processor(latest_file.suffix)
        
        try:
            output_files = processor.split_document(latest_file, output_dir)
            logger.success(f"Successfully processed latest file: {latest_file}")
            return output_files
        except Exception as e:
            logger.error(f"Error processing {latest_file}: {str(e)}")
            return []