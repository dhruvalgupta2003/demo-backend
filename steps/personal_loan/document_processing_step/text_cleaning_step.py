from pathlib import Path
from typing import Dict, Any, Optional
from zenml import step
from loguru import logger
import os

@step
def text_cleaning_step(extracted_files_dir: str) -> Optional[str]:
    """
    Step to clean and process the extracted text.
    
    Args:
        extracted_files_dir (str): Path to the extracted text file dir
        
    Returns:
        Optional[str]: Path to the cleaned text file dir or empty string if cleaning fails or None
    """ 

    try:
        input_path = extracted_files_dir
        
        # Check if input file exists
        if not os.path.exists(input_path):
            logger.error(f"Input file not found: {input_path}")
            return ""

        # Create output directory if it doesn't exist
        output_dir = os.path.join(os.environ.get('BASE_DIR'), 'data', 'cleaned_text_files')
        os.makedirs(output_dir, exist_ok=True)

        extracted_files = [f for f in os.listdir(extracted_files_dir) if f.endswith('.txt')]

        for file in extracted_files:
            file_path = os.path.join(extracted_files_dir, file)

            # Read and clean the text
            with open(file_path, 'r', encoding='utf-8') as infile:
                lines = infile.readlines()

            # Clean the text
            cleaned_lines = [
                line.strip() for line in lines 
                if line.strip()  # Skip empty lines
            ]

            # Create output path
            output_filename = f"{Path(file).stem}_cleaned.txt"
            output_path = os.path.join(output_dir, output_filename)

            # Save cleaned text
            with open(output_path, "w", encoding='utf-8') as outfile:
                outfile.write("\n".join(cleaned_lines))
            logger.success(f"Successfully cleaned text and saved to: {output_path}")
        
        # Verify file was written
        if os.path.getsize(output_dir) > 0:
            print(f"Successfully cleaned extracted text to {output_dir}")
            return output_dir
        else:
            print(f"Warning: Output file {output_dir} is empty")
            return None

    except Exception as e:
        logger.error(f"Error cleaning text: {str(e)}")
        return ""  # Return empty string instead of None

# if __name__ == "__main__":
#     response = text_cleaning_step('document-page1_extracted.txt')
#     if response:
#         print(f"Cleaned text saved to: {response}")
#     else:
#         print("Text cleaning failed")