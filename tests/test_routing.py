from app.agents.routing import SupportRouter
from app.agents.schemas import RoutingDecision
from app.utils.logger import logger


def test_routing() -> None:
    """Verify deterministic support-ticket routing."""

    router = SupportRouter()

    # --------------------------------------------------------------
    # 1. Product-based routing
    # --------------------------------------------------------------

    product_cases = {
        "DataBridge Pro": "Data Integration Team",
        "CloudSync": "Cloud Sync Team",
        "AnalyticsHub": "Analytics Team",
        "SecureVault": "Security & Identity Team",
        "WorkflowEngine": "Workflow Automation Team",
    }

    for product, expected_team in product_cases.items():

        result = router.route(
            product_area=product,
            category="Bug",
        )

        assert isinstance(
            result,
            RoutingDecision,
        )

        assert (
            result.recommended_team
            == expected_team
        )

        assert result.routing_reason

        logger.info(
            "Product routing passed | "
            "product={} | team={}",
            product,
            result.recommended_team,
        )

    logger.success(
        "All product routing tests passed."
    )

    # --------------------------------------------------------------
    # 2. Billing routing
    # --------------------------------------------------------------

    result = router.route(
        product_area=None,
        category="Billing",
        kb_match=True,
        kb_source=(
            "knowledge_base/"
            "billing/"
            "billing-and-plans.md"
        ),
    )

    assert (
        result.recommended_team
        == "Billing & Accounts Team"
    )

    assert result.routing_reason

    logger.success(
        "Billing routing test passed."
    )

    # --------------------------------------------------------------
    # 3. Onboarding routing
    # --------------------------------------------------------------

    result = router.route(
        product_area=None,
        category="Onboarding",
        kb_match=True,
        kb_source=(
            "knowledge_base/"
            "onboarding/"
            "onboarding-guide.md"
        ),
    )

    assert (
        result.recommended_team
        == "Customer Success / Onboarding Team"
    )

    assert result.routing_reason

    logger.success(
        "Onboarding routing test passed."
    )

    # --------------------------------------------------------------
    # 4. Authentication & SSO routing
    # --------------------------------------------------------------

    result = router.route(
        product_area=None,
        category="Bug",
        kb_match=True,
        kb_source=(
            "knowledge_base/"
            "troubleshooting/"
            "authentication-sso.md"
        ),
    )

    assert (
        result.recommended_team
        == "Security & Identity Team"
    )

    assert result.routing_reason

    logger.success(
        "Authentication & SSO routing test passed."
    )

    # --------------------------------------------------------------
    # 5. Performance & Integrations
    #    with known product
    # --------------------------------------------------------------

    result = router.route(
        product_area="CloudSync",
        category="Performance",
        kb_match=True,
        kb_source=(
            "knowledge_base/"
            "troubleshooting/"
            "performance-and-integrations.md"
        ),
        urgency="P2",
    )

    # Performance & Integrations does not have its
    # own team, so the known product determines routing.
    assert (
        result.recommended_team
        == "Cloud Sync Team"
    )

    assert result.routing_reason

    logger.success(
        "Performance & Integrations product routing test passed."
    )

    # --------------------------------------------------------------
    # 6. Category-based routing
    #    No product / no KB match
    # --------------------------------------------------------------

    result = router.route(
        product_area=None,
        category="Feature Request",
        kb_match=False,
    )

    assert (
        result.recommended_team
        == "Product Management Team"
    )

    assert result.routing_reason

    logger.success(
        "Category-based routing test passed."
    )

    # --------------------------------------------------------------
    # 7. Technical-support fallback
    # --------------------------------------------------------------

    result = router.route(
        product_area=None,
        category="Unknown Category",
        kb_match=False,
        kb_source=None,
    )

    assert (
        result.recommended_team
        == "Technical Support Team"
    )

    assert result.routing_reason

    logger.success(
        "Technical-support fallback test passed."
    )

    # --------------------------------------------------------------
    # 8. RoutingDecision structure
    # --------------------------------------------------------------

    assert isinstance(
        result,
        RoutingDecision,
    )

    assert result.recommended_team
    assert result.routing_reason

    logger.success(
        "RoutingDecision structure validation passed."
    )

    # --------------------------------------------------------------
    # Final validation
    # --------------------------------------------------------------

    logger.success(
        "Routing test passed successfully."
    )


if __name__ == "__main__":
    test_routing()