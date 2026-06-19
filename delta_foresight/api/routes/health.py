from fastapi import APIRouter

from delta_foresight.api.schemas import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["system"])
def health() -> HealthResponse:
    def _available(module: str) -> bool:
        try:
            __import__(module)
            return True
        except ImportError:
            return False

    return HealthResponse(
        status="ok",
        version="0.1.0",
        statsforecast_available=_available("statsforecast"),
        mlflow_available=_available("mlflow"),
        deltalake_available=_available("deltalake"),
    )
