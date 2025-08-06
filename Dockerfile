FROM python:3.11-slim-bullseye AS release

ENV WORKSPACE_ROOT=/app/
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV POETRY_VERSION=1.8.4
ENV DEBIAN_FRONTEND=noninteractive
ENV POETRY_NO_INTERACTION=1
ENV ZENML_ANALYTICS_OPT_IN=false
ENV MLFLOW_TRACKING_URI=http://localhost:5000

# Install system dependencies
RUN apt-get update -y \
    && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    python3-dev \
    libglib2.0-dev \
    libnss3-dev \
    curl \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Install Poetry using pip and clear cache
RUN pip install --no-cache-dir "poetry==$POETRY_VERSION" \
    && poetry config installer.max-workers 20

WORKDIR $WORKSPACE_ROOT

# Copy the poetry lock file and pyproject.toml file to install dependencies
COPY pyproject.toml poetry.lock $WORKSPACE_ROOT

# Install dependencies and activate virtual environment
RUN poetry config virtualenvs.create true --local \
    && poetry install --no-root --no-interaction --no-cache --without dev \
    && poetry self add 'poethepoet[poetry_plugin]' \
    && rm -rf ~/.cache/pypoetry/cache/ \
    && rm -rf ~/.cache/pypoetry/artifacts/

# Get the virtual environment path and store it for later use
RUN echo "$(poetry env info --path)" > /venv_path.txt

# Copy the rest of the application
COPY . $WORKSPACE_ROOT

# Create directories for volumes
RUN mkdir -p /app/mlflow_artifacts /app/zenml_store

# Initialize ZenML repository (using the poetry virtual environment)
RUN poetry run zenml init

# Expose necessary ports - ZenML (8237), MLflow (5000), API (8001)
EXPOSE 8237 5000 8001

# Set up healthcheck
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
  CMD curl -f http://localhost:8001/health || exit 1

# Create entrypoint script that activates the virtual environment
RUN echo '#!/bin/bash\n\
set -e\n\
\n\
# Activate the virtual environment\n\
VENV_PATH=$(cat /venv_path.txt)\n\
source $VENV_PATH/bin/activate\n\
echo "Virtual environment activated: $VENV_PATH"\n\
\n\
# Start ZenML server in the background with explicit host binding to 0.0.0.0\n\
echo "Starting ZenML server..."\n\
zenml up --host 0.0.0.0 --port 8237 &\n\
\n\
# Start MLflow server in the background\n\
echo "Starting MLflow server..."\n\
mlflow server --host 0.0.0.0 --port 5000 \
  --backend-store-uri sqlite:///mlflow.db \
  --default-artifact-root /app/mlflow_artifacts &\n\
\n\
# Wait for services to be ready\n\
echo "Waiting for services to start..."\n\
sleep 10\n\
\n\
# Register stack components\n\
echo "Registering MLflow tracker..."\n\
zenml experiment-tracker register mlflow_tracker --flavor=mlflow \
  --tracking_uri=http://localhost:5000 \
  --tracking_username=admin \
  --tracking_password=admin\n\
\n\
echo "Registering MLflow deployer..."\n\
zenml model-deployer register mlflow_deployer --flavor=mlflow\n\
\n\
# Register the stack\n\
echo "Registering experimental stack..."\n\
zenml stack register experimental_stack \
  -a default \
  -o default \
  -e mlflow_tracker \
  -d mlflow_deployer \
  --set\n\
\n\
echo "Starting Celery worker..."\n\
# Start the celery worker\n\
celery -A main.celery_app worker --loglevel=info &\n\
\n\
echo "Running main application..."\n\
# Run Script\n\
python run.py\n\
\n\
# Keep container running if application exits\n\
echo "Application exited. Keeping container alive..."\n\
tail -f /dev/null\n\
' > /app/entrypoint.sh

RUN chmod +x /app/entrypoint.sh

# Define volumes
VOLUME ["/app/mlflow_artifacts", "/app/zenml_store"]

# Set entrypoint
ENTRYPOINT ["/app/entrypoint.sh"]