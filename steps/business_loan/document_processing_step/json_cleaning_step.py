import json
from datetime import datetime
import shutil
from pathlib import Path
from typing import Optional, List, Dict, Any
from collections import Counter
from zenml import step
from loguru import logger
from dotenv import load_dotenv
import os
from langchain_community.document_loaders import JSONLoader
from langchain_groq import ChatGroq
from langchain.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

from tools.json_output_parser import extract_json_from_response
from tools.token_limited_chain import TokenLimitedChain
from tools.token_rate_limiter import TokenRateLimiter

load_dotenv()

def get_most_common_value(values: List[Any]) -> Any:
    """
    Get the most common non-null value from a list of values.
    Prioritizes non-null values, returns most common non-null value.
    If no non-null values exist, returns None.
    """
    # Filter out None and empty values
    non_null_values = [v for v in values if v is not None and v != '']
    
    if not non_null_values:
        return None
    
    # Convert values to strings for comparison
    str_values = list(map(str, non_null_values))
    
    # Get most common value
    return Counter(str_values).most_common(1)[0][0]

def combine_responses(responses: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Combine multiple responses by taking the most common non-null value for each field.
    
    Args:
        responses (List[Dict[str, Any]]): List of JSON responses to combine
    
    Returns:
        Dict[str, Any]: Combined response with most common non-null values
    """
    if not responses:
        return {}
    
    # Get all possible fields from all responses
    fields = set()
    for response in responses:
        fields.update(response.keys())
    
    combined = {}
    for field in fields:
        # Collect values for this field from all responses
        values = []
        for response in responses:
            if field in response and response[field] is not None:
                values.append(response[field])
        
        # Get most common value, prioritizing non-null
        combined_value = get_most_common_value(values)
        
        # If no common value found, use first non-null or None
        if combined_value is None:
            for response in responses:
                if field in response and response[field] is not None:
                    combined_value = response[field]
                    break
        
        # Convert back to original type if possible
        if combined_value is not None:
            try:
                # If all original values were numbers, convert back to number
                if all(isinstance(r.get(field, ''), (int, float)) for r in responses if field in r):
                    combined_value = float(combined_value) if '.' in str(combined_value) else int(combined_value)
            except (ValueError, AttributeError):
                pass
        
        combined[field] = combined_value
    
    return combined

def validate_response_fields(response: Dict[str, Any]) -> Dict[str, Any]:
    """
    Validate and clean a response dictionary by ensuring no field is null or empty.

    Args:
        response (Dict[str, Any]): The response dictionary to validate.

    Returns:
        Dict[str, Any]: The cleaned response dictionary.
    """
    defaults = {
        "companyName": "Unknown",
        "companyType": "private-limited-company",
        "yearsInBusiness": 0,
        "numberOfEmployees": 100,
        "annualTurnover": 0,
        "companyCreditScore": 500,
        "companyAccountsStatus": "up-to-date",
        "collateralOffered": "no-collateral",
        "guarantorDetails": "None",
        "previousLoans": 0,
        "previousLoanDefaults": "no",
        "accountingMethod": "accrual-basis",
        "accountantDetails": "Not Provided",
        "vatRegistrationNumber": "Unknown",
        "cash": 0,
        "accountsReceivable": 0,
        "inventory": 0,
        "currentInvestments": 0,
        "fixedAssets": 0,
        "accountsPayable": 0,
        "shortTermDebt": 0,
        "longTermDebt": 0,
        "accruedLiabilities": 0,
        "revenue": 0,
        "costOfGoodsSold": 0,
        "operatingExpenses": 0,
        "interestExpense": 0,
        "loanAmount": 0,
        "loanPurpose": "other",
        "loanDuration": 2,
        "preferredInterestRate": 7
    }

    for key, default_value in defaults.items():
        if key not in response or response[key] in (None, "", "N/A", "Unknown"):
            response[key] = default_value
    
    return response


@step
def json_cleaning_step(
    json_file_path: str, 
    clean_directory_path: str,
    output_file_path: Optional[str] = None,
    num_responses: int = 1
) -> dict:
    """
    Step to clean and process the JSON, generating multiple responses and combining them.

    Args:
        json_file_path (str): Path to the input JSON file.
        clean_directory_path (str): Path to the directory for cleaning.
        output_file_path (str): Path to save the cleaned JSON file.
        num_responses (int): Number of responses to generate and combine.

    Returns:
        dict: The cleaned and combined JSON object.    
    """
    try:
        # Clean directory handling
        if Path(clean_directory_path).exists():
            for item in Path(clean_directory_path).iterdir():
                if item.is_file():
                    item.unlink()
                elif item.is_dir():
                    shutil.rmtree(item)
            logger.info(f"Cleared split files from: {clean_directory_path}")
        else:
            logger.warning(f"Split directory does not exist: {clean_directory_path}")

        input_path = Path(json_file_path)
        logger.info(f"Processing file: {input_path}")

        if not input_path.exists() or not input_path.is_file():
            raise FileNotFoundError(f"Invalid file: {input_path}")

        if output_file_path is None:
            base_dir = os.environ.get("BASE_DIR", ".")
            output_file_path = Path(base_dir) / "data/final/json/final_response.json"
        else:
            output_file_path = Path(output_file_path)

        prompt = ChatPromptTemplate.from_template("""
        You are a Loan document analyst specialized in document to JSON object conversion. 
        Given the following context from a JSON file,clean and convert the json to the following
        *Return JSON OBJECT ONLY nothing else no comments*
        
        SAMPLE JSON SCHEMA:
        {{
            "companyName": "",
            "companyType": "", enums=["private-limited-company", "public-limited-company", "partnership", "sole-proprietorship"],
            "yearsInBusiness": "", // find from date of incorporation
            "numberOfEmployees": "", // if not mentioned take default as 100,
            "annualTurnover": "",
            "companyCreditScore": "", // if not mentioned take default randomly between the range of [500 to 850],
            "companyAccountsStatus": "" enums=[up-to-date, overdue],
            "collateralOffered": "", enums=["property", "inventory", "no-collateral", "equipment"],
            "guarantorDetails": "",
            "previousLoans": "", // if not mentioned take default as 0,
            "previousLoanDefaults": "", enums=[yes, no],
            "accountingMethod": "",enums= ["cash-basis", "accrual-basis"] ,
            "accountantDetails": "",
            "vatRegistrationNumber": "" // take gst no if VAT not available,
            "cash": "",
            "accountsReceivable": "",
            "inventory": "",
            "currentInvestments": "",
            "fixedAssets": "",
            "accountsPayable": "",
            "shortTermDebt": "",
            "longTermDebt": "",
            "accruedLiabilities": ""// if not mentioned take 0 as default,
            "revenue": "",
            "costOfGoodsSold": "",
            "operatingExpenses": "",
            "interestExpense": "",
            "loanAmount": "",
            "loanPurpose": "",enums= ["business-expansion", "equipment-purchase", "Working Capital", "debt-consolidation", "other"],
            "loanDuration": ""// default 2 years,
            "preferredInterestRate": "", if not mentioned take standard as 7
        }}
       
        Context
        {context}
        Extraction Rules:
        1. NEVER return "N/A" or null - use specified defaults or derive values
        2. For companyCreditScore: If not found, generate between 500-850
        3. For numberOfEmployees: Default to 100 if not found
        4. For previousLoans: Default to 0 if not found
        5. For accruedLiabilities: Default to 0 if not found
        6. For preferredInterestRate: Default to 7 if not found
        7. For yearsInBusiness: Calculate from incorporation date or registration date date format (dd/mm/yyyy), current date = {current_date}
        8. For companyAccountsStatus: Default to "up-to-date" if not found
        9. For accountingMethod: Default to "accrual-basis" if not found
        10.For loanDuration: Convert months in years find it in duration (loan-tenure/ loan term etc)
        
        Look for synonyms and related terms:
        - VAT/GST numbers are interchangeable
        - Look for "co-applicant" when "guarantor" isn't found
        - Consider "turnover" and "revenue" as related terms
        - "Fixed assets" might be listed as "property, plant and equipment"

        Only return the valid JSON object with all fields filled.
        """)

        llm = ChatGroq(
            model="llama3-8b-8192", #llama-3.1-8b-instant, llama3-70b-8192
            temperature=0,  # Small temperature for slight variation
            max_tokens=None,
            timeout=None,
            max_retries=2,
            api_key=os.environ.get("GROQ_API_KEY2")
        )
        
        output_parser = JsonOutputParser()
        base_chain = prompt | llm 
        
        # initialize token rate limiter
        rate_limiter = TokenRateLimiter(max_tokens_per_minute=20000)
        chain = TokenLimitedChain(base_chain, rate_limiter)

        # Read the input JSON
        with input_path.open("r", encoding="utf-8") as file:
            context = json.dumps(json.load(file), ensure_ascii=False)

        # Generate multiple responses
        responses = []
        current_date = datetime.date
        logger.info(f"Generating {num_responses} responses...")
        
        for i in range(num_responses):
            try:
                # calculate estimated tokens before processing
                estimated_tokens = rate_limiter.count_tokens(str(context))
                
                if estimated_tokens > 20000:
                    logger.warning(f"File {input_path} exceeds token limit. Splitting content...")
                    continue
                response = chain.invoke({"context": context, "current_date": current_date })
                json_response = extract_json_from_response(response.content)
                responses.append(json_response)
                logger.info(f"Generated response {i+1}/{num_responses}")
            except Exception as e:
                logger.error(f"Error generating response {i+1}: {e}")
                
        if not responses:
            raise Exception("No valid responses generated")

    # Combine responses to get the most common values 
        final_response = combine_responses(responses)
        final_response = validate_response_fields(final_response)
        # Process and save the output
        output_data = []
        if output_file_path.exists():
            with output_file_path.open("r", encoding="utf-8") as file:
                try:
                    output_data = json.load(file)
                except json.JSONDecodeError:
                    logger.warning(f"Invalid JSON in {output_file_path}, starting fresh.")

        output_data.append(final_response)

        # Save the final JSON
        output_file_path.parent.mkdir(parents=True, exist_ok=True)
        with output_file_path.open("w", encoding="utf-8") as file:
            json.dump(output_data, file, ensure_ascii=False, indent=4)

        logger.info(f"Final combined response saved to: {output_file_path}")
        
        return final_response

    except Exception as e:
        logger.error(f"Error in json_cleaning_step: {e}")
        return {}

if __name__ == "__main__":
    response = json_cleaning_step(
        json_file_path="/home/innobit/Desktop/work/Loan_APP/Backend/data/processed/json/response_data.json",
        clean_directory_path="/home/innobit/Desktop/work/Loan_APP/Backend/data/document_splits"
    )
    if response:
        print(f"Cleaned JSON saved to: {response}")
    else:
        print("JSON cleaning failed")