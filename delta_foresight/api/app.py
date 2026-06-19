from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from delta_foresight.api.routes.forecast import router as forecast_router
from delta_foresight.api.routes.health import router as health_router

app = FastAPI(
    title="Delta Foresight API",
    description=(
        "Query your Delta table's future the same way you query its past. "
        "Delta Foresight adds probabilistic time-forward queries to the Databricks Lakehouse."
    ),
    version="0.1.0",
    contact={"name": "Harshal Sant", "email": "harshalsant0@gmail.com"},
    license_info={"name": "Apache 2.0"},
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health_router)
app.include_router(forecast_router)


@app.get("/", include_in_schema=False)
def root():
    return {
        "name": "Delta Foresight",
        "version": "0.1.0",
        "docs": "/docs",
        "health": "/health",
    }
