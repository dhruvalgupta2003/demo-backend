import shutil
import time
from typing import Dict, List, Any, Optional
from pathlib import Path
import json
from dotenv import load_dotenv
import os
from zenml import step
from loguru import logger
from collections import Counter
from langchain_community.document_loaders import TextLoader
from langchain_groq import ChatGroq
from langchain.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

from tools.json_output_parser import extract_json_from_response
from tools.token_limited_chain import TokenLimitedChain
from tools.token_rate_limiter import TokenRateLimiter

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

def get_consensus_response(responses: List[Dict]) -> Dict:
    """
    Determine the consensus response by finding the most common non-null response.
    
    Args:
        responses (List[Dict]): List of JSON responses
    
    Returns:
        Dict: Consensus response
    """
    # Filter out None or empty responses
    valid_responses = [resp for resp in responses if resp and resp != {}]
    
    if not valid_responses:
        return {}
    
    # Convert responses to JSON strings for comparison
    response_strs = [json.dumps(resp, sort_keys=True) for resp in valid_responses]
    
    # Find the most common response
    response_counter = Counter(response_strs)
    most_common_str = response_counter.most_common(1)[0][0]
    
    # Convert back to dictionary
    return json.loads(most_common_str)

@step
def text_to_json_step(
    input_directory: str,
    output_file: str = os.path.join(os.environ.get('BASE_DIR'),"data", "processed", "json", "response_data.json"),
    attempts: int = 3
) -> Optional[str]:
    """
    Step to process cleaned text files and convert them to JSON format.
    Uses multiple attempts and consensus approach for JSON extraction.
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
        You are a specialized Loan Document Analyzer with expertise in comprehensive financial document analysis and JSON conversion. Your task is to meticulously extract and structure all financial information from the provided document context.

        Given the following context from a document, perform a detailed analysis and extract all relevant financial data into a structured JSON format.
        Your response **MUST ONLY** be a valid, parseable JSON object. Do not include any other text, explanations, or characters outside the JSON format.

        Context:
        {context}

        Requirements for Extraction:
        1. Financial Categories to Analyze:
        - Assets (both liquid and non-liquid)
        - Liabilities (short-term and long-term)
        - Income and Cash Flow Analysis
        - Credit Information (scores, history, existing obligations)
        - Loan Details (terms, amounts, rates, conditions)
        - Collateral Information
        - Financial Ratios and Metrics
        - Personal/Business Information

        2. Extraction Guidelines:
        - Follow the provided JSON schema strictly
        - Assign null for any missing fields - DO NOT SKIP ANY FIELDS
        - Look for semantic variations and synonyms in the context
        - Perform deep pattern matching for implicit information
        - Cross-reference related fields for consistency
        - Validate numerical values and formats
        - Maintain hierarchical relationships in nested objects

        3. Data Validation Rules:
        - Verify all monetary values are properly formatted
        - Ensure dates follow consistent format
        - Validate percentage values are within reasonable ranges
        - Check for logical consistency across related fields
        - Flag any anomalous or outlier values

        Schema Requirements:
        - Every field in the schema must be included in the output
        - Maintain the exact field names as specified
        - Preserve the nested structure of objects
        - Include array structures where specified
        - Follow type constraints (string, number, boolean, etc.)

        IMPORTANT:
        - **Your response must be JSON ONLY with no additional text, headers, or explanations.**
        - Any response that is not valid JSON will be considered a failure.
        - Ensure the JSON output is properly formatted and parsable.

        Return Type:
        - Valid JSON object ONLY.
        """)


        # Initialize the model
        llm = ChatGroq(
            model='llama3-8b-8192',
            # model='llama-3.1-8b-instant',
            #model='gemma2-9b-it',
            temperature=0,
            max_tokens=None,
            timeout=None,
            max_retries=2,
            api_key=os.environ.get('GROQ_API_KEY3')
        )
        # JSON output parser
        # output_parser = JsonOutputParser()
        
        base_chain = prompt | llm 
        
        # Ensure output directory exists
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Initialize token rate limiter
        rate_limiter = TokenRateLimiter(max_tokens_per_minute=30000)
        chain = TokenLimitedChain(base_chain, rate_limiter)
        
        # Process each file in batches
        for cleaned_file in cleaned_files:
            try:
                logger.info(f"Processing file: {cleaned_file.name}")
                
                # Load the text file
                loader = TextLoader(str(cleaned_file))
                loaded_docs = loader.load()
                
                # Calculate estimated tokens before processing
                text_content = loaded_docs[0].page_content
                estimated_tokens = rate_limiter.count_tokens(str(text_content))
                
                if estimated_tokens > 20000:
                    logger.warning(f"File {cleaned_file.name} exceeds token limit. Skipping...")
                    continue
                
                # Multiple attempts to extract JSON
                multiple_responses = []
                for attempt in range(attempts):
                    try:
                        response = chain.invoke({"context": loaded_docs})
                        # convert the response to json
                        json_response = extract_json_from_response(response.content)
                        multiple_responses.append(json_response)
                        time.sleep(1)  # Small delay between attempts
                    except Exception as e:
                        logger.error(f"Attempt {attempt + 1} failed: {str(e)}")
                        multiple_responses.append(None)
                
                # Get consensus response
                consensus_response = get_consensus_response(multiple_responses)
                
                # Store the response with metadata
                processed_response = {
                    "filename": cleaned_file.name,
                    "response": consensus_response,
                    "timestamp": str(Path(cleaned_file).stat().st_mtime),
                    "extraction_attempts": len(multiple_responses)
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

if __name__ == "__main__":
    res = text_to_json_step(input_directory='/home/innobit/Desktop/work/Loan_APP/Backend/data/cleaned_text_files')