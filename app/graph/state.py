from __future__ import annotations

from typing import Any, TypedDict

from app.agents.schemas import (
    KnowledgeBaseMatch,
    ResponseDraft,
    RoutingDecision,
    TicketClassification,
)


class TriageState(TypedDict):
    """
    Shared state for the Task 1 intelligent ticket-triage graph.

    Each LangGraph node reads the information it needs from this
    state and returns the fields it has produced or updated.
    """

    # --------------------------------------------------------------
    # Input ticket
    # --------------------------------------------------------------

    ticket: dict[str, Any]

    # --------------------------------------------------------------
    # Initial / final ticket classification
    # --------------------------------------------------------------

    classification: TicketClassification | None

    # --------------------------------------------------------------
    # Knowledge-base retrieval
    # --------------------------------------------------------------

    retrieved_results: list[dict[str, Any]]

    # --------------------------------------------------------------
    # Knowledge-base analysis
    # --------------------------------------------------------------

    knowledge_base_match: KnowledgeBaseMatch | None

    # --------------------------------------------------------------
    # Deterministic responder-team routing
    # --------------------------------------------------------------

    routing: RoutingDecision | None

    # --------------------------------------------------------------
    # Customer-facing first response
    # --------------------------------------------------------------

    response: ResponseDraft | None