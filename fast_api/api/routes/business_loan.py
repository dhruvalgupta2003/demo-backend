from fastapi import APIRouter, HTTPException, Depends
from ...models.business_loan import LoanApplication,LoanFraudApplication,LoanApplicationWithoutFraudType
from ...models.response import BusinessLoanEligibilityCheckResponse
from ...services.business_loan_service import BusinessLoanService

router = APIRouter(prefix='/business-loan')

@router.post("/check-eligibility", response_model=BusinessLoanEligibilityCheckResponse)
async def check_eligibility(
    application: LoanApplication,
    service: BusinessLoanService = Depends()
):
    try:
        criteria_result, eligibility_status = await service.check_eligibility(application)
        return BusinessLoanEligibilityCheckResponse(
            eligibility_status=eligibility_status,
            criteria_results=criteria_result
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
