from datetime import datetime as dt
from pathlib import Path

import click
from loguru import logger

from pipelines import (
    business_fraud_detection,
    business_fraud_type_classification,
    business_loan_approval_prediction,
    business_fraud_detection_deployment
)
from run_business_loan_all_pipelines import run_business_loan_all_pipelines


@click.command(
    help="""
AI Powered Loan Approval Prediction Project v0.0.1. 

Main entry point for the pipeline execution. 
This entrypoint is where everything comes together.

Run the ZenML AI Powered Loan Approval Prediction Project pipelines with various options.

Run a pipeline with the required parameters. This executes
all steps in the pipeline in the correct order using the orchestrator
stack component that is configured in your active ZenML stack.

Examples:

  \b
  # Run the pipeline with default options
  python run.py
               
  \b
  # Run the pipeline without cache
  python run.py --no-cache

"""
#   \b
  # Run all the data pipelines in one go
#   python run.py --run-end-to-end-data
)
@click.option(
    "--no-cache",
    is_flag=True,
    default=False,
    help="Disable caching for the pipeline run.",
)
# @click.option(
#     "--run-all-business-loan-pipelines",
#     is_flag=True,
#     default=False,
#     help="Whether to run all the business all pipelines in one go.",
# )
@click.option(
    "--run-business-fraud-detection",
    is_flag=True,
    default=False,
    help="Whether to run the Business Fraud Detection Pipeline.",
)
@click.option(
    "--run-business-fraud-type-classification",
    is_flag=True,
    default=False,
    help="Whether to run the Business Fraud Type Classification Pipeline.",
)
@click.option(
    "--run-business-loan-approval-prediction",
    is_flag=True,
    default=False,
    help="Whether to run the Business Loan Approval Prediction Pipeline.",
)
@click.option(
    "--run-business-fraud-detection-deployment",
    is_flag=True,
    default=False,
    help="Whether to run the Business Fraud Detection Deployment Pipeline."
)
@click.option(
    "--stop-service",
    is_flag=True,
    default=False,
    help="Stop existing model deployment services.",
)
def main(
    no_cache: bool = False,
    # run_all_business_loan_pipelines: bool = False,
    run_business_fraud_detection: bool = False,
    run_business_fraud_type_classification: bool = False,
    run_business_loan_approval_prediction: bool = False,
    run_business_fraud_detection_deployment: bool = False,
    stop_service: bool = False,
) -> None:
    assert (
        # run_all_business_loan_pipelines
        run_business_fraud_detection
        or run_business_fraud_type_classification
        or run_business_loan_approval_prediction
        or run_business_fraud_detection_deployment

    ), "Please specify an action to run."

    pipeline_args = {
        "enable_cache": not no_cache,
    }
    root_dir = Path(__file__).resolve().parent.parent

    # if run_all_business_loan_pipelines:
    #     run_args_end_to_end = {}
    #     pipeline_args["run_name"] = f"run_all_business_pipelines_run_{dt.now().strftime('%Y_%m_%d_%H_%M_%S')}"
    #     run_all_business_loan_pipelines.with_options(**pipeline_args)(**run_args_end_to_end)

    if run_business_fraud_detection:
        run_args_bfd = {}
        pipeline_args["run_name"] = f"business_fraud_detection_run_{dt.now().strftime('%Y_%m_%d_%H_%M_%S')}"
        business_fraud_detection.with_options(**pipeline_args)(**run_args_bfd)

    if run_business_fraud_type_classification:
        run_args_bftc = {}
        pipeline_args["run_name"] = f"business_fraud_type_classification_run_{dt.now().strftime('%Y_%m_%d_%H_%M_%S')}"
        business_fraud_type_classification.with_options(**pipeline_args)(**run_args_bftc)

    if run_business_loan_approval_prediction:
        run_args_blap = {}
        pipeline_args["run_name"] = f"business_loan_approval_prediction_run_{dt.now().strftime('%Y_%m_%d_%H_%M_%S')}"
        business_loan_approval_prediction.with_options(**pipeline_args)(**run_args_blap)
        
    
    ### Deployment Pipelines
    if run_business_fraud_detection_deployment:
        run_args = {"stop_service": stop_service}
        pipeline_args["run_name"] = f"business_fraud_detection_deployment_run_{dt.now().strftime('%Y_%m_%d_%H_%M_%S')}"
        business_fraud_detection_deployment.with_options(**pipeline_args)(**run_args)


if __name__ == "__main__":
    main()
