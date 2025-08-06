from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from .api.routes import business_loan, personal_loan, document_upload, health
from .core.model_loader import ModelLoader

app = FastAPI(
    title="Loan Approval Prediction API",
    description="API for processing loan applications",
    version="1.0.0"
)

# CORS middleware configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize model loader
model_loader = ModelLoader()

# Include routers
app.include_router(business_loan.router)
app.include_router(personal_loan.router)
app.include_router(document_upload.router)
app.include_router(health.router)

@app.on_event("startup")
async def startup_event():
    try:
        await model_loader.load_all_models()
        logger.info("All models loaded successfully!")
    except Exception as e:
        logger.error(f"Error during startup: {e}")
        raise