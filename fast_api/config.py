import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

class Settings:
    BASE_DIR = os.getenv('BASE_DIR')
    MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB
    VALID_DOCUMENT_TYPES = {
        'loan-application': 'loan_application',
        'balance-sheet': 'balance_sheet',
        'income-statement': 'income_statement',
        'cash-flow': 'cash_flow',
        'income-receits': 'income_receits',
        'bank-statements': 'bank_statements',
        'tax-returns': 'tax_returns'
    }
    UPLOAD_DIR = Path("data/uploads")
    REDIS_URL = os.getenv('REDIS_URL')

settings = Settings()
