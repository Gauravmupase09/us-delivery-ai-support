from pydantic import ValidationError

from app.agents.schemas import (
    TicketCategory,
    UrgencyTier,
    TicketClassification,
    KnowledgeBaseMatch,
    RoutingDecision,
    ResponseDraft,
    TriageResult,
)


def test_triage_schemas() -> None:
    # ----------------------------------------------------------
    # Test classification
    # ----------------------------------------------------------

    classification = TicketClassification(
        product_area="CloudSync",
        category=TicketCategory.BUG,
        urgency=UrgencyTier.P2,
        reasoning=(
            "Users are unable to synchronize files, "
            "indicating a product defect with major impact."
        ),
    )

    assert classification.product_area == "CloudSync"
    assert classification.category == TicketCategory.BUG
    assert classification.urgency == UrgencyTier.P2

    print("TicketClassification validation passed.")

    # ----------------------------------------------------------
    # Test KB match
    # ----------------------------------------------------------

    kb_match = KnowledgeBaseMatch(
        matched=True,
        relevant_document=(
            "knowledge_base/products/cloudsync.md"
        ),
        evidence=[
            "The document describes synchronization failures."
        ],
    )

    assert kb_match.matched is True
    assert kb_match.relevant_document
    assert kb_match.evidence

    print("KnowledgeBaseMatch validation passed.")

    # ----------------------------------------------------------
    # Test routing
    # ----------------------------------------------------------

    routing = RoutingDecision(
        responder_team="Product Support"
    )

    assert routing.responder_team == "Product Support"

    print("RoutingDecision validation passed.")

    # ----------------------------------------------------------
    # Test response
    # ----------------------------------------------------------

    response = ResponseDraft(
        draft=(
            "Hi, we understand that you are experiencing "
            "issues with CloudSync synchronization."
        )
    )

    assert response.draft

    print("ResponseDraft validation passed.")

    # ----------------------------------------------------------
    # Test complete triage result
    # ----------------------------------------------------------

    result = TriageResult(
        ticket_id="TKT-10042",
        classification=classification,
        knowledge_base_match=kb_match,
        routing=routing,
        response=response,
    )

    assert result.ticket_id == "TKT-10042"
    assert result.classification.urgency == UrgencyTier.P2
    assert result.knowledge_base_match.matched is True
    assert result.routing.responder_team == "Product Support"
    assert result.response.draft

    print("TriageResult validation passed.")

    # ----------------------------------------------------------
    # Verify invalid urgency is rejected
    # ----------------------------------------------------------

    try:
        TicketClassification(
            product_area="CloudSync",
            category="Bug",
            urgency="P5",
            reasoning="Invalid urgency test.",
        )

        raise AssertionError(
            "P5 should not be accepted."
        )

    except ValidationError:
        print("Invalid urgency validation passed.")

    # ----------------------------------------------------------
    # Verify invalid category is rejected
    # ----------------------------------------------------------

    try:
        TicketClassification(
            product_area="CloudSync",
            category="Random Category",
            urgency="P2",
            reasoning="Invalid category test.",
        )

        raise AssertionError(
            "Invalid category should not be accepted."
        )

    except ValidationError:
        print("Invalid category validation passed.")

    print("Schema test passed successfully.")


if __name__ == "__main__":
    test_triage_schemas()