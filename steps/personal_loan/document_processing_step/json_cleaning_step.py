import json
import shutil
from pathlib import Path
from typing import Optional
from zenml import step
from loguru import logger
from dotenv import load_dotenv
import os
from langchain_community.document_loaders import JSONLoader
from langchain_groq import ChatGroq
from langchain.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

load_dotenv()

@step
def json_cleaning_step(
    json_file_path: str, 
    clean_directory_path: str,
    output_file_path: Optional[str] = None,
) -> dict:
    """
    Step to clean and process the JSON.

    Args:
        json_file_path (str): Path to the input JSON file.
        output_file_path (str): Path to save the cleaned JSON file.

    Returns:
        dict: The cleaned JSON object.    
    """
    try:
        # After processing all documents, clean the clean_directory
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

        # Verify input file exists
        if not input_path.exists() or not input_path.is_file():
            raise FileNotFoundError(f"Invalid file: {input_path}")

        # Set default output path if not provided
        if output_file_path is None:
            base_dir = os.environ.get("BASE_DIR", ".")
            output_file_path = Path(base_dir) / "data/final/json/final_response.json"
        else:
            output_file_path = Path(output_file_path)

        # Initialize LLM chain
        prompt = ChatPromptTemplate.from_template("""
        You are a Loan document analyst specialized in document to JSON object conversion. 
        Given the following context from a JSON file,clean and convert the json to the following
        
        SAMPLE JSON SCHEMA:
        {{
            "fullName": "",
            "age": "",
            "retirementAge": "",
            "maritalStatus": "", enums=["single", "married", "divorced", "widowed"],
            "dependents": "",
            "educationLevel": "", enums=["high-school", "associate", "bachelor", "master", "doctorate"],
            "nationality": "",
            "employmentStatus": "",enums=["employed", "unemployed", "self-employed"],
            "employerType": "", enums=["private", "public", "self-employed", "other"],
            "jobTenure": "",
            "residencyStatus": "",enums=["permanent-resident", "temporary-visa", "citizen"],
            "yearsInUK": "",
            "annualIncome": "",
            "monthlyDebtPayments": "",
            "annualExpenses": "",
            "annualBonuses": "",
            "monthlySavings": "",
            "homeOwnershipStatus": "", enums=["own", "rent", "mortgage", "other"],
            "rentPayments": "",
            "savingsBalance": "",
            "checkingBalance": "",
            "totalAssets": "",
            "totalLiabilities": "",
            "netWorth": "",
            "creditScore": "",
            "creditCardUtilization": "", enums=['low', 'medium', 'high', 'very-high'],
            "openCreditLines": "",
            "creditInquiries": "",
            "paymentHistory": "",
            "lengthOfCreditHistory": "",
            "loanAmount": "",
            "loanDuration": "",
            "interestRate": "",
            "loanPurpose": "", enums=["home", "auto", "education", "debt-consolidation", "other"],
            "previousLoanDefaults": "",
            "bankruptcyHistory": "",
            "healthInsuranceStatus": "", enums=["insured", "uninsured"],
            "lifeInsuranceStatus": "", enums=["insured", "uninsured"],
            "carInsuranceStatus": "", enums=["insured", "uninsured"],
            "homeInsuranceStatus": "", enums=["insured", "uninsured"],
            "otherInsurancePolicies": ""
        }}
       
        Context
        {context}

        Extract all the information into a Given JSON object.
        - Follow the JSON schema strictly during extraction.
        - Generate null for missing entities.
        - Ensure the extracted JSON object is in the required format.
        - Use the enums values for the respective fields.
        - If guarantorDetails were not present , use the co-applicant details
        - look for similar semantic meaning values in the context and try to map them to corresponding keys in json schema.
        only return the json.
        """)

        llm = ChatGroq(
            model="llama3-8b-8192",
            temperature=0,
            max_tokens=None,
            timeout=None,
            max_retries=2,
            api_key=os.environ.get("GROQ_API_KEY")
        )

        output_parser = JsonOutputParser()
        chain = prompt | llm | output_parser

        # Read the input JSON
        with input_path.open("r", encoding="utf-8") as file:
            context = json.dumps(json.load(file), ensure_ascii=False)

        # Invoke the chain
        response = chain.invoke({"context": context})

        # Process and append the output
        output_data = []
        if output_file_path.exists():
            with output_file_path.open("r", encoding="utf-8") as file:
                try:
                    output_data = json.load(file)
                except json.JSONDecodeError:
                    logger.warning(f"Invalid JSON in {output_file_path}, starting fresh.")

        output_data.append(response)

        # Save the final JSON
        output_file_path.parent.mkdir(parents=True, exist_ok=True)
        with output_file_path.open("w", encoding="utf-8") as file:
            json.dump(output_data, file, ensure_ascii=False, indent=4)

        logger.info(f"Cleaned JSON saved to: {output_file_path}")
        return response

    except Exception as e:
        logger.error(f"Error cleaning JSON: {e}")
        return {}

# if __name__ == "__main__":
#     response = json_cleaning_step(
#         json_file_path="/home/innobit/Desktop/work/Loan_APP/Backend/data/processed/json/response_data.json",
#         clean_directory_path="/home/innobit/Desktop/work/Loan_APP/Backend/data/document_splits"
#     )
#     if response:
#         print(f"Cleaned JSON saved to: {response}")
#     else:
#         print("JSON cleaning failed")
