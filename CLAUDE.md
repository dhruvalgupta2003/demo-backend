# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Common Development Commands

### Package Management
- `poetry install` - Install dependencies
- `poetry run python -m <command>` - Run commands in poetry virtual environment

### Development Server
- `python run.py` - Start FastAPI development server (localhost:8001)
- `poetry run uvicorn main:app --host 0.0.0.0 --port 8001 --reload` - Alternative server start

### ML Pipeline Training Commands (via Poe the Poet)
Business Loan Pipelines:
- `poetry poe run-business-loan-fraud-detection-pipeline` - Train business fraud detection model
- `poetry poe run-business-loan-fraud-type-classification-pipeline` - Train business fraud type classification model  
- `poetry poe run-business-loan-approval-prediction-pipeline` - Train business loan approval model

Personal Loan Pipelines:
- `poetry poe run-personal-loan-fraud-detection-pipeline` - Train personal fraud detection model
- `poetry poe run-personal-loan-fraud-type-classification-pipeline` - Train personal fraud type classification model
- `poetry poe run-personal-loan-approval-prediction-pipeline` - Train personal loan approval model

### Docker Commands
- `poetry poe build-docker-image` - Build Docker image
- `poetry poe bash-docker-container` - Run container with bash shell
- `docker-compose up` - Start full application stack with Redis

### Celery Commands
- `poetry poe run-celery-worker` - Start Celery worker for background document processing

### Testing & Linting
- `pytest` - Run tests (if test framework configured)
- `ruff` - Code linting (configured as dev dependency)

## Architecture Overview

### Core Structure
This is a loan application processing system with ML-powered fraud detection, built using:
- **FastAPI** for REST API endpoints
- **ZenML** for ML pipeline orchestration  
- **MLflow** for model tracking and deployment
- **Celery + Redis** for asynchronous document processing
- **Poetry** for dependency management

### Key Components

**FastAPI Application Structure:**
- `fast_api/main.py` - Main FastAPI app with model loading
- `main.py` - Legacy monolithic FastAPI app (1000+ lines, contains all endpoints)
- `run.py` - Development server entry point

**ML Pipeline Architecture:**
- `pipelines/` - ZenML pipelines for business and personal loan processing
- `steps/` - Individual pipeline steps (data ingestion, feature engineering, model building, etc.)
- `src/` - Core ML utilities (data processing, model building, evaluation)
- `models/` - Trained model artifacts (.pkl files)

**Document Processing:**
- `tools/` - Utilities for loan eligibility checking and document parsing
- Supports PDF, Word, Excel document uploads and processing
- Uses LangChain + Groq for document extraction and JSON conversion

### Model Types
The system handles 6 different ML models:
1. Business loan fraud detection
2. Business loan fraud type classification  
3. Business loan approval prediction
4. Personal loan fraud detection
5. Personal loan fraud type classification
6. Personal loan approval prediction

### API Endpoints Structure
- `/health` - Health check with model loading status
- `/upload` - Document upload with validation
- `/business_*` - Business loan endpoints (eligibility, fraud detection, approval)
- `/personal_*` - Personal loan endpoints (eligibility, fraud detection, approval)
- `/business_document_processing` - Async document processing (returns task ID)
- `/task_status/{task_id}` - Check processing task status

### Environment Configuration
- Uses `.env` file for configuration
- Key variables: `BASE_DIR`, `REDIS_URL`, `MLFLOW_TRACKING_URI`
- Models loaded from `models/` directory on startup

### Development Notes
- The codebase has two FastAPI entry points (`main.py` and `fast_api/main.py`) - prefer the modular `fast_api/` structure for new development
- Models are loaded asynchronously on application startup
- Document processing runs as background Celery tasks
- Uses Pydantic models for request/response validation
- CORS enabled for all origins in development