from loguru import logger

from app.agents.schemas import (
    KnowledgeBaseMatch,
    ResponseDraft,
    RoutingDecision,
    TicketClassification,
)
from app.graph.triage_graph import SupportTriageGraph


def test_triage_graph() -> None:
    """Verify the complete support-ticket triage workflow."""

    # --------------------------------------------------------------
    # Test ticket
    # --------------------------------------------------------------

    ticket = {
        "ticket_id": "TEST-TKT-001",
        "account_id": "ACC-TEST-001",
        "company": "Test Company",
        "subject": "Users cannot log in through SSO",
        "body": (
            "Several users are unable to log in through SSO "
            "after our identity provider configuration was changed. "
            "The issue is affecting access to the platform."
        ),
    }

    logger.info(
        "Starting triage graph test | ticket_id={}",
        ticket["ticket_id"],
    )

    # --------------------------------------------------------------
    # Initialize graph
    # --------------------------------------------------------------

    triage_graph = SupportTriageGraph()

    logger.success(
        "Support triage graph initialized."
    )

    # --------------------------------------------------------------
    # Execute complete graph
    # --------------------------------------------------------------

    result = triage_graph.invoke(ticket)

    logger.info(
        "Triage graph execution completed."
    )

    # --------------------------------------------------------------
    # Verify final state structure
    # --------------------------------------------------------------

    assert result is not None

    assert "ticket" in result
    assert "classification" in result
    assert "retrieved_results" in result
    assert "knowledge_base_match" in result
    assert "routing" in result
    assert "response" in result

    logger.success(
        "Final state structure validation passed."
    )

    # --------------------------------------------------------------
    # Verify ticket
    # --------------------------------------------------------------

    assert result["ticket"] == ticket

    logger.success(
        "Ticket preservation validation passed."
    )

    # --------------------------------------------------------------
    # Verify classification
    # --------------------------------------------------------------

    classification = result["classification"]

    assert classification is not None
    assert isinstance(
        classification,
        TicketClassification,
    )

    assert classification.product_area
    assert classification.category is not None
    assert classification.urgency is not None
    assert classification.reasoning.strip()

    logger.success(
        "Classification validation passed | "
        "product={} | category={} | urgency={}",
        classification.product_area,
        classification.category.value,
        classification.urgency.value,
    )

    # --------------------------------------------------------------
    # Verify KB retrieval
    # --------------------------------------------------------------

    retrieved_results = result["retrieved_results"]

    assert isinstance(
        retrieved_results,
        list,
    )

    assert len(retrieved_results) > 0
    assert len(retrieved_results) <= 5

    for retrieved_result in retrieved_results:

        assert "chunk_id" in retrieved_result
        assert "score" in retrieved_result
        assert "text" in retrieved_result
        assert "metadata" in retrieved_result

        assert retrieved_result["chunk_id"]
        assert isinstance(
            retrieved_result["score"],
            float,
        )
        assert retrieved_result["text"]
        assert isinstance(
            retrieved_result["metadata"],
            dict,
        )

    logger.success(
        "KB retrieval validation passed | results={}",
        len(retrieved_results),
    )

    # --------------------------------------------------------------
    # Verify KB analysis
    # --------------------------------------------------------------

    kb_match = result["knowledge_base_match"]

    assert kb_match is not None
    assert isinstance(
        kb_match,
        KnowledgeBaseMatch,
    )

    assert isinstance(
        kb_match.matched,
        bool,
    )

    if kb_match.matched:
        assert kb_match.relevant_document
        assert len(kb_match.evidence) > 0

    logger.success(
        "KB analysis validation passed | matched={}",
        kb_match.matched,
    )

    # --------------------------------------------------------------
    # Verify routing
    # --------------------------------------------------------------

    routing = result["routing"]

    assert routing is not None
    assert isinstance(
        routing,
        RoutingDecision,
    )

    assert routing.recommended_team.strip()
    assert routing.routing_reason.strip()

    logger.success(
        "Routing validation passed | team={}",
        routing.recommended_team,
    )

    # --------------------------------------------------------------
    # Verify customer response
    # --------------------------------------------------------------

    response = result["response"]

    assert response is not None
    assert isinstance(
        response,
        ResponseDraft,
    )

    assert response.draft.strip()

    logger.success(
        "Response generation validation passed."
    )

    # --------------------------------------------------------------
    # Final validation
    # --------------------------------------------------------------

    logger.success(
        "=========================================================="
    )

    logger.success(
        "TRIAGE GRAPH TEST PASSED SUCCESSFULLY"
    )

    logger.success(
        "Ticket ID: {}",
        ticket["ticket_id"],
    )

    logger.success(
        "Product: {}",
        classification.product_area,
    )

    logger.success(
        "Category: {}",
        classification.category.value,
    )

    logger.success(
        "Urgency: {}",
        classification.urgency.value,
    )

    logger.success(
        "KB Match: {}",
        kb_match.matched,
    )

    logger.success(
        "Responder Team: {}",
        routing.recommended_team,
    )

    logger.success(
        "=========================================================="
    )


if __name__ == "__main__":
    test_triage_graph()