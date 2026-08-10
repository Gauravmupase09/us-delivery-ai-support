from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class TicketCategory(str, Enum):
    BUG = "Bug"
    FEATURE_REQUEST = "Feature Request"
    HOW_TO = "How-To"
    PERFORMANCE = "Performance"
    BILLING = "Billing"
    INTEGRATION = "Integration"
    ONBOARDING = "Onboarding"
    DATA_LOSS = "Data Loss"


class UrgencyTier(str, Enum):
    P1 = "P1"
    P2 = "P2"
    P3 = "P3"
    P4 = "P4"


class TicketClassification(BaseModel):
    product_area: str = Field(
        ...,
        description="Product area identified from the ticket.",
    )

    category: TicketCategory

    urgency: UrgencyTier

    reasoning: str = Field(
        ...,
        description=(
            "Reasoning supporting the product area, "
            "category, and urgency classification."
        ),
    )


class KnowledgeBaseMatch(BaseModel):
    matched: bool

    relevant_document: str | None = None

    evidence: list[str] = Field(
        default_factory=list,
    )


class RoutingDecision(BaseModel):
    recommended_team: str
    routing_reason: str


class ResponseDraft(BaseModel):
    draft: str


class TriageResult(BaseModel):
    ticket_id: str | None = None

    classification: TicketClassification

    knowledge_base_match: KnowledgeBaseMatch

    routing: RoutingDecision

    response: ResponseDraft