from __future__ import annotations


class DeltaForesightError(Exception):
    """Base exception for all Delta Foresight errors."""


class InsufficientHistoryError(DeltaForesightError):
    def __init__(self, found: int, required: int):
        super().__init__(
            f"Insufficient history: found {found} observations, "
            f"need at least {required}. Provide more historical data or reduce min_history."
        )
        self.found = found
        self.required = required


class NoForecastableColumnsError(DeltaForesightError):
    def __init__(self, table: str):
        super().__init__(
            f"No forecastable numeric columns found in '{table}'. "
            "Ensure your table has numeric columns and a datetime index column."
        )


class ForesightNotFittedError(DeltaForesightError):
    def __init__(self):
        super().__init__(
            "DeltaForesight has not been fitted. Call .fit() before .predict()."
        )


class DeltaReadError(DeltaForesightError):
    def __init__(self, table: str, reason: str):
        super().__init__(f"Failed to read Delta table '{table}': {reason}")
        self.table = table


class MaterializeError(DeltaForesightError):
    def __init__(self, output: str, reason: str):
        super().__init__(f"Failed to materialize forecast to '{output}': {reason}")


class ForecastHorizonError(DeltaForesightError):
    def __init__(self, horizon: int, max_horizon: int):
        super().__init__(
            f"Forecast horizon {horizon} days exceeds maximum allowed {max_horizon} days."
        )


class InvalidConfidenceError(DeltaForesightError):
    def __init__(self, confidence: float):
        super().__init__(
            f"Confidence level must be between 0 and 1, got {confidence}."
        )
