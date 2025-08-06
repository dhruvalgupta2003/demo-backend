import json
from typing import Any, Dict, Optional
from fastapi import FastAPI, HTTPException, File, UploadFile,Query, Path
from pydantic import BaseModel
from pathlib import Path as PathLibPath
from pipelines.personal_loan.personal_document_processing_pipeline import personal_document_processing_pipeline
from tools.check_business_loan_eligibility import check_business_loan_eligibility
from tools.check_personal_loan_eligibility import check_personal_loan_eligibility
from pipelines.business_loan.business_document_processing_pipeline import business_document_processing_pipeline
import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
import aiofiles
from datetime import datetime
import os
import pandas as pd
import joblib
import numpy as np
from dotenv import load_dotenv
from fastapi.middleware.cors import CORSMiddleware

# import celery
from celery import Celery
from celery.result import AsyncResult


load_dotenv()  # Load the .env file 

class LoanFraudApplication(BaseModel):
    CompanyType: int
    NumberOfEmployees: int
    YearsInBusiness: float
    CompanyCreditScore: float
    CompanyAccountsStatus: int
    Cash: float
    AccountsReceivable: float
    Inventory: float
    CurrentInvestments: float
    FixedAssets: float
    AccountsPayable: float
    ShortTermDebt: float
    AccruedLiabilities: float
    LongTermDebt: float
    Revenue: float
    AnnualTurnover: float
    CostOfGoodsSold: float
    OperatingExpenses: float
    InterestExpense: float
    LoanAmount: float
    LoanPurpose: int
    LoanDuration: int
    PreferredInterestRate: float
    CollateralOffered: int
    GuarantorDetails: int
    PreviousLoans: int
    PreviousLoanDefaults: int
    AccountingMethodUsed: int
    AccountantDetails: int
    VATRegistrationNumber: int
    CurrentAssets: float
    TotalAssets: float
    CurrentLiabilities: float
    TotalLiabilities: float
    TotalEquity: float
    GrossProfit: float
    OperatingIncome: float
    NetProfit: float
    CurrentRatio: float
    QuickRatio: float
    InventoryTurnover: float
    DebtToEquityRatio: float
    OperatingMargin: float
    ReturnOnAssets: float
    WorkingCapital: float
    NetProfitMargin: float
    CashFlowFromOperations: float
    LoanToTurnoverRatio: float
    AssetTurnoverRatio: float
    EmployeeProductivity: float
    LoanPerEmployee: float
    EligibilityStatus: Optional[int] = None
    TurnoverRatio: float
    ProfitRatio: float
    RiskScore: float
    Creditworthiness: float

class LoanApplication(BaseModel):
    CompanyType: int
    NumberOfEmployees: int
    YearsInBusiness: float
    CompanyCreditScore: float
    CompanyAccountsStatus: int
    Cash: float
    AccountsReceivable: float
    Inventory: float
    CurrentInvestments: float
    FixedAssets: float
    AccountsPayable: float
    ShortTermDebt: float
    AccruedLiabilities: float
    LongTermDebt: float
    Revenue: float
    AnnualTurnover: float
    CostOfGoodsSold: float
    OperatingExpenses: float
    InterestExpense: float
    LoanAmount: float
    LoanPurpose: int
    LoanDuration: int
    PreferredInterestRate: float
    CollateralOffered: int
    GuarantorDetails: int
    PreviousLoans: int
    PreviousLoanDefaults: int
    AccountingMethodUsed: int
    AccountantDetails: int
    VATRegistrationNumber: int
    CurrentAssets: float
    TotalAssets: float
    CurrentLiabilities: float
    TotalLiabilities: float
    TotalEquity: float
    GrossProfit: float
    OperatingIncome: float
    NetProfit: float
    CurrentRatio: float
    QuickRatio: float
    InventoryTurnover: float
    DebtToEquityRatio: float
    OperatingMargin: float
    ReturnOnAssets: float
    WorkingCapital: float
    NetProfitMargin: float
    CashFlowFromOperations: float
    IsFraud: Optional[int] = 0
    FraudType: Optional[int] = 0
    LoanToTurnoverRatio: float
    AssetTurnoverRatio: float
    EmployeeProductivity: float
    LoanPerEmployee: float
    EligibilityStatus: Optional[int] = None
    TurnoverRatio: float
    ProfitRatio: float
    RiskScore: float
    Creditworthiness: float
    
class LoanApplicationWithoutFraudType(BaseModel):
    CompanyType: int
    NumberOfEmployees: int
    YearsInBusiness: float
    CompanyCreditScore: float
    CompanyAccountsStatus: int
    Cash: float
    AccountsReceivable: float
    Inventory: float
    CurrentInvestments: float
    FixedAssets: float
    AccountsPayable: float
    ShortTermDebt: float
    AccruedLiabilities: float
    LongTermDebt: float
    Revenue: float
    AnnualTurnover: float
    CostOfGoodsSold: float
    OperatingExpenses: float
    InterestExpense: float
    LoanAmount: float
    LoanPurpose: int
    LoanDuration: int
    PreferredInterestRate: float
    CollateralOffered: int
    GuarantorDetails: int
    PreviousLoans: int
    PreviousLoanDefaults: int
    AccountingMethodUsed: int
    AccountantDetails: int
    VATRegistrationNumber: int
    CurrentAssets: float
    TotalAssets: float
    CurrentLiabilities: float
    TotalLiabilities: float
    TotalEquity: float
    GrossProfit: float
    OperatingIncome: float
    NetProfit: float
    CurrentRatio: float
    QuickRatio: float
    InventoryTurnover: float
    DebtToEquityRatio: float
    OperatingMargin: float
    ReturnOnAssets: float
    WorkingCapital: float
    NetProfitMargin: float
    CashFlowFromOperations: float
    IsFraud: Optional[int] = None  # Retaining IsFraud field as it was in the original class.
    LoanToTurnoverRatio: float
    AssetTurnoverRatio: float
    EmployeeProductivity: float
    LoanPerEmployee: float
    EligibilityStatus: Optional[int] = None  # Retaining EligibilityStatus field as it was in the original class.
    TurnoverRatio: float
    ProfitRatio: float
    RiskScore: float
    Creditworthiness: float
    
class PersonalLoanApplication(BaseModel):
    CreditScore: float
    AnnualIncome: float
    LoanAmount: float
    LoanDuration: int
    Age: int
    ResidencyStatus: int
    YearsInUK: int
    EmploymentStatus: int
    MaritalStatus: int
    RetirementAge: int
    NumberOfDependents: int
    EducationLevel: int
    HomeOwnershipStatus: int
    MonthlyDebtPayments: float
    CreditCardUtilizationRate: float
    NumberOfOpenCreditLines: int
    NumberOfCreditInquiries: int
    DebtToIncomeRatio: float
    BankruptcyHistory: int
    LoanPurpose: int
    PreviousLoanDefaults: int
    InterestRate: float
    PaymentHistory: int
    SavingsAccountBalance: float
    TotalAssets: float
    TotalLiabilities: float
    NetWorth: float
    LengthOfCreditHistory: int
    RentPayments: float
    HealthInsuranceStatus: int
    LifeInsuranceStatus: int
    CarInsuranceStatus: int
    HomeInsuranceStatus: int
    MonthlySavings: float
    AnnualBonuses: float
    AnnualExpenses: float
    EmployerType: int
    JobTenure: int
    IncomeToAssetRatio: float
    DebtPaymentToIncomeRatio: float
    AssetToLiabilityRatio: float
    CreditScoreToHistoryRatio: float
    EligibilityStatus: Optional[int] = None
    SavingsToIncomeRatio: float
    LoanToIncomeRatio: float
    MonthlyIncomeToDebtRatio: float
    RiskScore: float
    Creditworthiness: float

   
class PersonalLoanFraudTypeApplication(BaseModel):
    CreditScore: float
    AnnualIncome: float
    LoanAmount: float
    LoanDuration: int
    Age: int
    ResidencyStatus: int
    YearsInUK: int
    EmploymentStatus: int
    MaritalStatus: int
    RetirementAge: int
    NumberOfDependents: int
    EducationLevel: int
    HomeOwnershipStatus: int
    MonthlyDebtPayments: float
    CreditCardUtilizationRate: float
    NumberOfOpenCreditLines: int
    NumberOfCreditInquiries: int
    DebtToIncomeRatio: float
    BankruptcyHistory: int
    LoanPurpose: int
    PreviousLoanDefaults: int
    InterestRate: float
    PaymentHistory: int
    SavingsAccountBalance: float
    TotalAssets: float
    TotalLiabilities: float
    NetWorth: float
    LengthOfCreditHistory: int
    RentPayments: float
    HealthInsuranceStatus: int
    LifeInsuranceStatus: int
    CarInsuranceStatus: int
    HomeInsuranceStatus: int
    MonthlySavings: float
    AnnualBonuses: float
    AnnualExpenses: float
    EmployerType: int
    JobTenure: int
    IsFraud: int
    IncomeToAssetRatio: float
    DebtPaymentToIncomeRatio: float
    AssetToLiabilityRatio: float
    CreditScoreToHistoryRatio: float
    EligibilityStatus: int
    SavingsToIncomeRatio: float
    LoanToIncomeRatio: float
    MonthlyIncomeToDebtRatio: float
    RiskScore: float
    Creditworthiness: float
    
class PersonalLoanApprovalApplication(BaseModel):
    CreditScore: float
    AnnualIncome: float
    LoanAmount: float
    LoanDuration: int
    Age: int
    ResidencyStatus: int
    YearsInUK: int
    EmploymentStatus: int
    MaritalStatus: int
    RetirementAge: int
    NumberOfDependents: int
    EducationLevel: int
    HomeOwnershipStatus: int
    MonthlyDebtPayments: float
    CreditCardUtilizationRate: float
    NumberOfOpenCreditLines: int
    NumberOfCreditInquiries: int
    DebtToIncomeRatio: float
    BankruptcyHistory: int
    LoanPurpose: int
    PreviousLoanDefaults: int
    InterestRate: float
    PaymentHistory: int
    SavingsAccountBalance: float
    TotalAssets: float
    TotalLiabilities: float
    NetWorth: float
    LengthOfCreditHistory: int
    RentPayments: float
    HealthInsuranceStatus: int
    LifeInsuranceStatus: int
    CarInsuranceStatus: int
    HomeInsuranceStatus: int
    MonthlySavings: float
    AnnualBonuses: float
    AnnualExpenses: float
    EmployerType: int
    JobTenure: int
    IsFraud: Optional[int] = None
    FraudType: Optional[int] = None
    IncomeToAssetRatio: float
    DebtPaymentToIncomeRatio: float
    AssetToLiabilityRatio: float
    CreditScoreToHistoryRatio: float
    EligibilityStatus: int
    SavingsToIncomeRatio: float
    LoanToIncomeRatio: float
    MonthlyIncomeToDebtRatio: float
    RiskScore: float
    Creditworthiness: float

class BusinessLoanEligibilityCheckResponse(BaseModel):
    eligibility_status: str
    criteria_results: Dict[str, str]
    failure_reasons: Optional[Dict[str,str]]

class PersonalLoanEligibilityCheckResponse(BaseModel):
    eligibility_status: str
    criteria_results: Dict[str,str]

class FraudDetectionPredictionResponse(BaseModel):
    is_fraud: bool
    fraud_probability: float
    confidence_score: float
    
class FraudTypePredictionResponse(BaseModel):
    fraud_type: str
    fraud_type_probability: float
    confidence_score: float

class LoanApprovalPredictionResponse(BaseModel):
    loan_approved: bool
    loan_approved_probability: float
    confidence_score: float

class ModelLoader:
    def __init__(self):
        self.business_fraud_detection_model = None
        self.business_fraud_type_classification_model = None
        self.business_loan_approval_prediction_model = None
        self.personal_fraud_detection_model = None
        self.personal_fraud_type_classification_model = None
        self.personal_loan_approval_model = None
    
    async def load_business_fraud_detection_model(self):
        try:
            model_path = os.path.join(os.environ.get('BASE_DIR'), "models", "business_loan_models" ,"business_loan_fraud_detection_model.pkl")
            self.business_fraud_detection_model = joblib.load(model_path)
        except Exception as e:
            raise Exception(f"Failed to load fraud detection model from file: {str(e)}")

    async def load_business_fraud_type_classification_model(self):
        try:
            model_path = os.path.join(os.environ.get('BASE_DIR'), "models", "business_loan_models" ,"business_loan_fraud_type_classification_model.pkl")
            self.business_fraud_type_classification_model= joblib.load(model_path)
        except Exception as e:
            raise Exception(f"Failed to load fraud type classification model from file: {str(e)}")

    async def load_business_loan_approval_prediction_model(self):
        try:
            model_path = os.path.join(os.environ.get('BASE_DIR'), "models", "business_loan_models" ,"business_loan_approval_prediction_model.pkl")
            self.business_loan_approval_prediction_model= joblib.load(model_path)
        except Exception as e:
            raise Exception(f"Failed to load approval prediction model from file: {str(e)}")
        
    
    async def load_personal_fraud_detection_model(self):
        try:
            model_path = os.path.join(os.environ.get('BASE_DIR'), "models", "personal_loan_models", "personal_loan_fraud_detection_model.pkl")
            self.personal_fraud_detection_model = joblib.load(model_path)
        except Exception as e:
            raise Exception(f"Failed to load personal fraud detection model from file: {str(e)}")

    async def load_personal_fraud_type_classification_model(self):
        try:
            model_path = os.path.join(os.environ.get('BASE_DIR'), "models", "personal_loan_models", "personal_loan_fraud_type_classification_model.pkl")
            self.personal_fraud_type_classification_model = joblib.load(model_path)
        except Exception as e:
            raise Exception(f"Failed to load personal fraud type classification model from file: {str(e)}")

    async def load_personal_loan_approval_model(self):
        try:
            model_path = os.path.join(os.environ.get('BASE_DIR'), "models", "personal_loan_models", "personal_loan_approval_prediction_model.pkl")
            self.personal_loan_approval_model = joblib.load(model_path)
        except Exception as e:
            raise Exception(f"Failed to load personal loan approval model from file: {str(e)}")

app = FastAPI(
    title="Business Loan Approval Prediction API",
    description="API for detecting fraudulent business loan applications",
    version="1.0.0"
)
BASE_UPLOAD_DIR = PathLibPath("data/uploads")
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB

# Valid document types mapping
VALID_DOCUMENT_TYPES = {
    'loan-application': 'loan_application',
    'balance-sheet': 'balance_sheet',
    'income-statement': 'income_statement',
    'cash-flow': 'cash_flow',
    'income-receits': 'income_receits',
    'bank-statements': 'bank_statements',
    'tax-returns': 'tax_returns'
}

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins; specify list if needed, e.g., ["http://localhost", "https://yourdomain.com"]
    allow_credentials=True,
    allow_methods=["*"],  # Allows all HTTP methods; specify list if needed, e.g., ["GET", "POST"]
    allow_headers=["*"],  # Allows all headers; specify list if needed, e.g., ["Content-Type", "Authorization"]
)

# Create a global model loader instance
model_loader = ModelLoader()

@app.on_event("startup")
async def startup_event():
    try:
        # Load business loan models
        await model_loader.load_business_fraud_detection_model()
        await model_loader.load_business_fraud_type_classification_model()
        await model_loader.load_business_loan_approval_prediction_model()

        # # Load personal loan models
        await model_loader.load_personal_fraud_detection_model()
        await model_loader.load_personal_fraud_type_classification_model()
        await model_loader.load_personal_loan_approval_model()
        
        logger.info("All models loaded successfully!!")

    except Exception as e:
        print(f"Error during startup: {str(e)}")
        # You might want to exit the application here if model loading is critical
        # import sys
        # sys.exit(1)

# -- File Upload Apis --------------------------------------------------------------------------------
class UploadValidationError(HTTPException):
    pass

def get_upload_dir(document_id: str) -> PathLibPath:
    """Get the appropriate upload directory based on document type."""
    # Convert document_id to safe directory name
    safe_dir_name = VALID_DOCUMENT_TYPES.get(document_id)
    if not safe_dir_name:
        raise UploadValidationError(
            status_code=400,
            detail=f"Invalid document type: {document_id}"
        )
    # Create directory path
    upload_dir = BASE_UPLOAD_DIR / safe_dir_name
    upload_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Document-specific upload directory: {upload_dir.absolute()}")
    return upload_dir

async def validate_upload(file: UploadFile) -> None:
    """Validate the uploaded file."""
    if not file.filename:
        raise UploadValidationError(
            status_code=400,
            detail="No filename provided"
        )

    # Define allowed file extensions
    allowed_extensions = ['.pdf', '.doc', '.docx', '.xls', '.xlsx']

    # Check if file has an allowed extension
    if not any(file.filename.lower().endswith(ext) for ext in allowed_extensions):
        raise UploadValidationError(
            status_code=400,
            detail="Only PDF, Excel, or Word files are allowed"
        )
    
    # Check file size
    file_size = 0
    chunk_size = 1024 * 1024  # 1MB chunks
    
    while chunk := await file.read(chunk_size):
        file_size += len(chunk)
        if file_size > MAX_FILE_SIZE:
            raise UploadValidationError(
                status_code=400,
                detail=f"File size exceeds maximum limit of {MAX_FILE_SIZE // (1024 * 1024)}MB"
            )
    
    # Reset file position for later reading
    await file.seek(0)

async def save_upload_file(file: UploadFile, upload_dir: PathLibPath) -> PathLibPath:
    """Save the uploaded file to disk."""
    try:
        # Generate unique filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_filename = f"{timestamp}_{(file.filename)}"
        file_path = upload_dir / safe_filename
        
        async with aiofiles.open(file_path, 'wb') as out_file:
            while chunk := await file.read(1024 * 1024):  # Read in 1MB chunks
                await out_file.write(chunk)
        
        return file_path
    
    except Exception as e:
        logger.error(f"Error saving file: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail="Failed to save file"
        )
        
@app.post('/upload')
async def upload_file(file: UploadFile = File(...), document_id: str = Query(..., description="Type of document being uploaded")
):
    """
    Handle file upload with validation and error handling.
    Files are saved in subdirectories based on document type.
    """
    try:
        # Get appropriate upload directory
        upload_dir = get_upload_dir(document_id)

        # Validate the upload
        await validate_upload(file)
        logger.info(f"Uploading {file.filename} as {document_id}")

        # save the file
        file_path = await save_upload_file(file, upload_dir)

        return {
            "message": "File uploaded successfully",
            "document_type": document_id,
            "filename": file_path.name,
            "path": str(file_path)
        }
    except UploadValidationError as e:
        raise e

    except Exception as e:
        logger.error(f"Unexpected error during upload: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred during upload"
        )

    finally:
        await file.close()

# get uploaded file info
@app.get("/uploads/{document_id}/{filename}")
async def get_upload_info(
    filename: str,
    document_id: str = Path(..., description="ID of the document the file belongs to")
):
    """
    Get information about an uploaded file.
    Args:
        filename: Name of the file to retrieve information for
        document_id: ID of the document the file belongs to
    
    Returns:
        dict: File metadata including filename, size, and creation timestamp
        
    Raises:
        HTTPException: If file is not found
    """
    file_path = BASE_UPLOAD_DIR / document_id / filename

    if not file_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"File {filename} not found for document {document_id}"
        )
    stats = file_path.stat()
    return {
        "filename": filename,
        "document_id": document_id,
        "size": stats.st_size,
        "created": datetime.datetime.fromtimestamp(stats.st_ctime).isoformat()
    }

# delete the uploaded file(cleaning)
@app.delete("/uploads/{document_id}/{filename}")
async def delete_upload(
    filename: str,
    document_id: str = Path(..., description="ID of document the file belongs to")
) -> Dict[str, str]:
    """Delete an uploaded file.
    
    Args:
        filename: Name of the file to delete
        document_id: ID of the document the file belongs to
        
    Returns:
        dict: Success message confirming deletion
        
    Raises:
        HTTPException: If file is not found or deletion fails
    """
    file_path = BASE_UPLOAD_DIR / document_id / filename
    
    if not file_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"File {filename} not found for document {document_id}"
        )
    
    try:
        # Check if path is outside BASE_UPLOAD_DIR to prevent directory traversal
        if not file_path.resolve().is_relative_to(BASE_UPLOAD_DIR):
            raise HTTPException(
                status_code=400,
                detail="Invalid file path"
            )
            
        file_path.unlink(missing_ok=False)
        logger.info(f"Successfully deleted file {filename} for document {document_id}")
        
        return {
            "message": f"File {filename} deleted successfully",
            "document_id": document_id
        }
        
    except PermissionError:
        logger.error(f"Permission denied when deleting {filename} for document {document_id}")
        raise HTTPException(
            status_code=403,
            detail="Permission denied when deleting file"
        )
    except Exception as e:
        logger.error(f"Error deleting file {filename} for document {document_id}: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail="Internal server error while deleting file"
        )
        
# Document processing Pipeline --------------------------------------------------------

## ----------- Initialize celery app ------------------------------
celery_app = Celery(
    'document_processor',
    broker= os.getenv('REDIS_URL'),
    backend= os.getenv('REDIS_URL')
)

## ------------------ Configure Celery ----------------------------------
celery_app.conf.update(
    task_serializer='json',
    accept_content=['json'],
    result_serializer='json',
    timezone='UTC',
    enable_utc=True,
    connection_retry_on_startup=True
)
## ----------------- define celery task --------------------
@celery_app.task(bind=True)
def process_document_pipeline_run_task(self, document_type: str):
    """
    Celery task that runs the document processing pipeline.
    Updates the task status as it progresses.
    """
    try:
        # Update the task status to indicate it's started
        self.update_state(state="PROGRESS", meta={'status': 'Started document processing pipeline'})
        
        # run the pipeline
        if document_type == 'business':
            result = business_document_processing_pipeline()
        elif document_type == 'personal':
            result = personal_document_processing_pipeline()
        
        final_dir = os.path.join(os.environ.get('BASE_DIR'),'data', 'final', 'json', 'final_response.json')
        with open(final_dir, 'r', encoding='UTF-8') as f:
            response_data = json.load(f)
        
        return {
            'status': 'SUCCESS',
            'result': response_data
        }
    except Exception as e:
        logger.error(f"Error running document process pipeline: {str(e)}")
        return{
            'status': "FAILURE",
            'error': str(e)
        }

## RESPONSE MODELS -------------------
class TaskResponse(BaseModel):
    task_id: str
    status: str

class TaskStatus(BaseModel):
    task_id: str
    status: str
    result: Dict[str, Any]
    
@app.post("/business_document_processing", response_model=TaskResponse)
async def business_document_processing():
    """
    Endpoint to trigger business document processing pipeline.
    Returns:
        task ID that can be used to check the status
    """
    try:
        task = process_document_pipeline_run_task.delay(document_type="business")
        
        return {"status": "PENDING", "task_id":task.id}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/personal_document_processing", response_model=TaskResponse)
async def personal_document_processing():
    """
    Endpoint to trigger personal document processing pipeline.
    Returns:
        task ID that can be used to check the status
    """
    try:
        task = process_document_pipeline_run_task.delay(document_type="personal")
        
        return {"status": "PENDING", "task_id":task.id}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
## --------- Get Task status api -------------------------
@app.get("/task_status/{task_id}", response_model=TaskStatus)
async def get_task_status(task_id: str):
    """
    Endpoint to check the status of a processing task.
    """
    try:
        task_result = AsyncResult(task_id, app=celery_app)
        logger.debug(f"Task result: {task_result.result}, Ready: {task_result.ready()}")

        if task_result.failed():
            return{
                'task_id':task_id,
                'status': "FAILED",
                "error": {"error": str(task_result.result)}
            }
        result = task_result.result if task_result.ready() else {}
        
        return {
            'task_id':task_id,
            'status':task_result.status,
            'result':result
        }
    except Exception as e:
        logging.error(f"Error occurred: {e}")
        return {
            'task_id': task_id,
            'status': "FAILED",
            'result': {"error": str(e)}
        }

# - Business Loan Apis ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@app.post("/check-business-loan-eligibility", response_model=BusinessLoanEligibilityCheckResponse)
async def check_for_business_loan_eligibility(application:LoanApplication):
    try:
        input_data = pd.Series(application.dict())
        
        # Check Eligibility
        criteria_result, eligibility_status, failure_reasons = check_business_loan_eligibility(input_data)

        return BusinessLoanEligibilityCheckResponse(
            eligibility_status=eligibility_status,
            criteria_results=criteria_result,
            failure_reasons = failure_reasons
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict-business-fraud", response_model=FraudDetectionPredictionResponse)
async def predict_business_fraud(application: LoanFraudApplication):
    # Check if the model is loaded
    if model_loader.business_fraud_detection_model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded. Please try again later."
        )
    
    try:
        # Convert the application data to DataFrame
        input_data = pd.DataFrame([application.dict()])
        
        # Convert integer columns to floats if they may contain missing values
        for col in input_data.select_dtypes(include=['int']).columns:
            if input_data[col].isnull().any():  # Convert only if there are missing values
                input_data[col] = input_data[col].astype(float)

        # Make prediction
        prediction = model_loader.business_fraud_detection_model.predict_proba(input_data)
        logger.info(prediction)
        
        # Assuming predict_proba output is a probability for fraud in the second column
        fraud_probability = prediction[0][1] if isinstance(prediction[0], (list, np.ndarray)) else prediction[0]
        is_fraud = fraud_probability > 0.5
        
        # Prepare and return the response
        return FraudDetectionPredictionResponse(
            fraud_probability=float(fraud_probability),
            is_fraud=bool(is_fraud),
            confidence_score=float(fraud_probability if isinstance(fraud_probability, (int, float)) else np.max(prediction[0]))
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict-business-fraud-type", response_model=FraudTypePredictionResponse)
async def predict_business_fraud_type(application: LoanApplicationWithoutFraudType):
    if model_loader.business_fraud_type_classification_model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded. Please try again later."
        )

    try:
        input_data = pd.DataFrame([application.dict()])
        print(input_data)
        # input_array = input_data.to_numpy()
        
        # Make prediction
        prediction = model_loader.business_fraud_type_classification_model.predict(input_data)
        
        # Mapping of the fraud types to their corresponding numeric values
        fraud_type_mapping = {
            'No Fraud': 0,
            'Shell Company': 1,
            'Financial Statement Fraud': 2,
            'Collateral Fraud': 3,
            'Identity Theft': 4,
            'Straw Owner': 5
        }

        # Assuming prediction[0] returns an array-like structure and getting the predicted fraud type index
        fraud_type_index = prediction[0]  # This should be an integer index or a list/array
        
        # Map the fraud type index to the corresponding label
        # Assuming the model output corresponds directly to the fraud types listed
        # If prediction[0] is a class index, use this to get the fraud type
        fraud_type = list(fraud_type_mapping.keys())[fraud_type_index]
        
        # Get the fraud type probability (the second value in the prediction, or adjust as per your model's output format)
        fraud_type_probability = prediction[0][1] if isinstance(prediction[0], (list, np.ndarray)) else prediction[0]

        # Return the mapped fraud type and confidence score
        return FraudTypePredictionResponse(
            fraud_type= fraud_type,
            fraud_type_probability=float(fraud_type_probability),
            confidence_score=float(fraud_type_probability)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error during prediction: {str(e)}")

@app.post("/predict-business-loan-approval", response_model=LoanApprovalPredictionResponse)
async def predict_business_loan_approval_status(application: LoanApplication):
    if model_loader.business_loan_approval_prediction_model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded. Please try again later."
        )
    try:
         # Convert application data to DataFrame
        input_data = pd.DataFrame([application.dict()])
        
        # Get probability scores
        probabilities = model_loader.business_loan_approval_prediction_model.predict_proba(input_data)
        
        if probabilities.shape != (1, 2):
            logger.error(f"Unexpected probability shape: {probabilities.shape}")
            raise ValueError("Model returned unexpected probability format")
        
        # Extract probability for approval (class 1)
        loan_approved_probability = float(probabilities[0, 1])
        
        # Determine approval status
        loan_approved = loan_approved_probability >= 0.5
        
        logger.info(f"Loan prediction: approved={loan_approved}, "
                   f"probability={loan_approved_probability:.3f}")
        
        return LoanApprovalPredictionResponse(
            loan_approved=int(loan_approved),
            loan_approved_probability=loan_approved_probability,
            confidence_score=loan_approved_probability
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# - Personal Loan Apis ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@app.post("/check-personal-loan-eligibility", response_model=PersonalLoanEligibilityCheckResponse)
async def check_for_personal_loan_eligibility(application:PersonalLoanApplication):
    try:
        input_data = pd.Series(application.dict())
        
        # Check Eligibility
        result = check_personal_loan_eligibility(input_data)

        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict-personal-fraud", response_model=FraudDetectionPredictionResponse)
async def predict_personal_fraud(application: PersonalLoanApplication):
    if model_loader.personal_fraud_detection_model is None:
        raise HTTPException(
            status_code=503,
            detail="Personal loan fraud detection model is not loaded. Please try again later."
        )

    try:
        input_data = pd.DataFrame([application.dict()])
        prediction = model_loader.personal_fraud_detection_model.predict(input_data)
        fraud_probability = prediction[0][1] if isinstance(prediction[0], (list, np.ndarray)) else prediction[0]
        is_fraud = fraud_probability > 0.5

        return FraudDetectionPredictionResponse(
            fraud_probability=float(fraud_probability),
            is_fraud=bool(is_fraud),
            confidence_score=float(fraud_probability if isinstance(fraud_probability, (int, float)) else np.max(prediction[0]))
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict-personal-fraud-type", response_model=FraudTypePredictionResponse)
async def predict_personal_fraud_type(application: PersonalLoanFraudTypeApplication):
    if model_loader.personal_fraud_type_classification_model is None:
        raise HTTPException(
            status_code=503,
            detail="Personal loan fraud type classification model is not loaded. Please try again later."
        )

    try:
        input_data = pd.DataFrame([application.dict()])
        prediction = model_loader.personal_fraud_type_classification_model.predict(input_data)
        prediction_probabilities = model_loader.personal_fraud_type_classification_model.predict_proba(input_data)
        
        # Map fraud type index to string
        fraud_type_mapping = {
            'Identity Theft': 1,
            'Income Manipulation': 2,
            'Employment Fabrication': 3,
            'Asset Inflation': 4,
            'Synthetic Identity': 5,
            'No Fraud': 0
        }

        fraud_type_index = prediction[0]
        fraud_type = list(fraud_type_mapping.keys())[fraud_type_index]
        fraud_type_probability = prediction_probabilities[0][fraud_type_index]
        return FraudTypePredictionResponse(
            fraud_type=fraud_type,
            fraud_type_probability=float(fraud_type_probability),
            confidence_score=float(100 - fraud_type_probability)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error during prediction: {str(e)}")
@app.post("/predict-personal-loan-approval", response_model=LoanApprovalPredictionResponse)
async def predict_personal_loan_approval(application: PersonalLoanApprovalApplication):
    if model_loader.personal_loan_approval_model is None:
        raise HTTPException(
            status_code=503,
            detail="Personal loan approval prediction model is not loaded. Please try again later."
        )

    try:
        input_data = pd.DataFrame([application.dict()])
        prediction = model_loader.personal_loan_approval_model.predict(input_data)
        prediction_probabilities = model_loader.personal_loan_approval_model.predict_proba(input_data)
        loan_approved_probability = prediction_probabilities[0][prediction]
        loan_approved = loan_approved_probability > 0.5

        return LoanApprovalPredictionResponse(
            loan_approved=bool(loan_approved),
            loan_approved_probability=float(loan_approved_probability),
            confidence_score=float(loan_approved_probability)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# --------------------------------------------------------------------------------
@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "business_fraud_detection_model_loaded": model_loader.business_fraud_detection_model is not None,
        "business_fraud_type_classification_model_loaded": model_loader.business_fraud_type_classification_model is not None,
        "business_loan_approval_model_loaded": model_loader.business_loan_approval_prediction_model is not None,
        "personal_fraud_detection_model_loaded": model_loader.personal_fraud_detection_model is not None,
        "personal_fraud_type_classification_model_loaded": model_loader.personal_fraud_type_classification_model is not None,
        "personal_loan_approval_model_loaded": model_loader.personal_loan_approval_model is not None
    }
