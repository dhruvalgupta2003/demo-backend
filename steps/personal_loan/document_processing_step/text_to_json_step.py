from typing import Dict, List, Any, Optional
from pathlib import Path
import json
from dotenv import load_dotenv
import os
from zenml import step
from loguru import logger
from langchain_community.document_loaders import TextLoader
from langchain_groq import ChatGroq
from langchain.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

# configure environment variables
load_dotenv()

class TextProcessingError(Exception):
    """Custom exception for text processing errors."""
    pass

def append_to_json(file_path: Path, new_data: Dict) -> bool:
    """
    Properly append new data to a JSON file while maintaining JSON structure.
    
    Args:
        file_path (Path): Path to the JSON file
        new_data (Dict): New data to append
        
    Returns:
        bool: Success status
    """
    try:
        if not file_path.exists():
            # If file doesn't exist, create it with an empty list
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump([], f)
        
        # Read existing data
        with open(file_path, 'r+', encoding='utf-8') as file:
            # Move cursor to beginning of file
            file.seek(0)
            # Try to load existing data
            try:
                data = json.load(file)
            except json.JSONDecodeError:
                # If file is empty or invalid, start with empty list
                data = []
            
            # Append new data
            data.append(new_data)
            
            # Move cursor to beginning and truncate file
            file.seek(0)
            file.truncate()
            
            # Write updated data
            json.dump(data, file, ensure_ascii=False, indent=4)
            
        return True
    except Exception as e:
        logger.error(f"Error appending to JSON: {str(e)}")
        return False

@step
def text_to_json_step(
    input_directory: str,
    output_file: str = os.path.join(os.environ.get('BASE_DIR'),"data", "processed", "json", "response_data.json"),
) -> Optional[str]:
    """
    Step to process cleaned text files and convert them to JSON format.
    Appends new data to existing JSON file instead of overwriting.
    """
    result = {
        "success": False,
        "input_directory": input_directory,
        "output_file": output_file,
        "processed_files": [],
        "error": None,
        "responses": []
    }

    try:
        # Validate input directory
        folder = Path(input_directory)
        if not folder.exists():
            raise FileNotFoundError(f"Input directory not found: {input_directory}")
        
        # Get all cleaned text files
        cleaned_files = list(folder.glob("*.txt"))
        if not cleaned_files:
            logger.warning("No cleaned text files found in the input directory")
            result["success"] = True
            return result
            
        logger.info(f"Found {len(cleaned_files)} text files to process")
        
        # Initialize LLMChain
        prompt = ChatPromptTemplate.from_template("""
        You are a Loan document analyst specialized in document to JSON object conversion. 
        Given the following context from a document, extract the text values for all the fields and return them in a JSON object format.
       
        Context
        {context}

        Extract all the information into a JSON object.
        - Follow the JSON schema strictly during extraction.
        - Generate null for missing entities.
        - look for similar semantic meaning values in the context and try to map them to corresponding keys in json schema.
        only return the json.
        - Don't miss any field read the context very carefully.
        """)

        # Initialize the model
        llm = ChatGroq(
            model='gemma2-9b-it',
            temperature=0,
            max_tokens=None,
            timeout=None,
            max_retries=2,
            api_key=os.environ.get('GROQ_API_KEY')
        )
        # JSON output parser
        output_parser = JsonOutputParser()
        
        chain = prompt | llm | output_parser
        
        # Ensure output directory exists
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Process each file
        for cleaned_file in cleaned_files:
            try:
                logger.info(f"Processing file: {cleaned_file.name}")
                
                # Load the text file
                loader = TextLoader(str(cleaned_file))
                loaded_docs = loader.load()
                
                # Process the document using the chain
                response = chain.invoke({"context": loaded_docs})
                
                # Store the response with metadata
                processed_response = {
                    "filename": cleaned_file.name,
                    "response": response,
                    "timestamp": str(Path(cleaned_file).stat().st_mtime)
                }
                
                # Append to JSON file
                if append_to_json(output_path, processed_response):
                    result["responses"].append(processed_response)
                    result["processed_files"].append(cleaned_file.name)
                    logger.debug(f"Successfully processed and appended: {cleaned_file.name}")
                else:
                    logger.error(f"Failed to append {cleaned_file.name} to JSON file")
                
            except Exception as e:
                logger.error(f"Error processing file {cleaned_file.name}: {str(e)}")
                continue
        
        logger.success(f"Successfully processed {len(result['responses'])} files")
        result["success"] = True
        return output_file
        
    except Exception as e:
        error_msg = f"Error in text processing: {str(e)}"
        logger.error(error_msg)
        result["error"] = error_msg
        return result

# if __name__ == "__main__":
#     res = text_to_json_step(input_directory='/home/innobit/Desktop/work/Loan_APP/Backend/data/cleaned_text_files')