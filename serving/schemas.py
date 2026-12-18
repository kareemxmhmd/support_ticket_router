from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"


class TicketRequest(BaseModel):
    subject: str = Field(default="", description="Ticket subject line")
    body: str = Field(default="", description="Ticket body text")


class PredictionResponse(BaseModel):
    queue: str = Field(..., description="Predicted support department")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Model confidence score")
