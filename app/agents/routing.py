from __future__ import annotations

from loguru import logger

from app.agents.schemas import RoutingDecision


class SupportRouter:
    """
    Deterministic routing engine for support tickets.

    Routing is based on:
    1. Cross-product/support domains
    2. Product area
    3. Issue category
    4. Safe technical-support fallback

    The router does not use an LLM. Classification and KB retrieval
    provide the context; this component makes the final team decision.
    """

    # ------------------------------------------------------------------
    # Product routing
    # ------------------------------------------------------------------

    PRODUCT_TEAMS: dict[str, str] = {
        "DataBridge Pro": "Data Integration Team",
        "CloudSync": "Cloud Sync Team",
        "AnalyticsHub": "Analytics Team",
        "SecureVault": "Security & Identity Team",
        "WorkflowEngine": "Workflow Automation Team",
    }

    # ------------------------------------------------------------------
    # Cross-product KB domains
    # ------------------------------------------------------------------

    KB_DOMAIN_TEAMS: dict[str, str] = {
        "billing": "Billing & Accounts Team",
        "billing & plans": "Billing & Accounts Team",
        "onboarding": "Customer Success / Onboarding Team",
        "authentication & sso": "Security & Identity Team",
        "authentication": "Security & Identity Team",
        "sso": "Security & Identity Team",
    }

    # ------------------------------------------------------------------
    # Category-based fallback routing
    # ------------------------------------------------------------------

    CATEGORY_TEAMS: dict[str, str] = {
        "Billing": "Billing & Accounts Team",
        "Onboarding": "Customer Success / Onboarding Team",
        "Integration": "Technical Support Team",
        "Performance": "Technical Support Team",
        "Data Loss": "Technical Support Team",
        "Bug": "Technical Support Team",
        "Feature Request": "Product Management Team",
        "How-To": "Technical Support Team",
    }

    DEFAULT_TEAM = "Technical Support Team"

    def route(
        self,
        *,
        product_area: str | None,
        category: str,
        kb_match: bool = False,
        kb_source: str | None = None,
        urgency: str | None = None,
    ) -> RoutingDecision:
        """
        Determine the recommended responder team.

        Args:
            product_area:
                One of the five supported product areas.

            category:
                Classified issue category.

            kb_match:
                Whether the ticket matched a known KB pattern.

            kb_source:
                Relevant KB document/source when available.

            urgency:
                P1-P4 urgency, used to provide routing context.

        Returns:
            A validated RoutingDecision.
        """

        product = (
            product_area.strip()
            if product_area
            else None
        )

        normalized_category = category.strip()

        source = (
            kb_source.strip().lower()
            if kb_source
            else ""
        )

        # --------------------------------------------------------------
        # 1. Cross-product KB domains have highest priority
        # --------------------------------------------------------------

        kb_team = self._route_from_kb_source(source)

        if kb_team:
            reason = (
                f"The ticket matches the cross-product "
                f"knowledge-base domain '{kb_source}', "
                f"which is handled by {kb_team}."
            )

            logger.info(
                "Routing decision | team={} | reason={}",
                kb_team,
                reason,
            )

            return RoutingDecision(
                recommended_team=kb_team,
                routing_reason=reason,
            )

        # --------------------------------------------------------------
        # 2. Product-specific routing
        # --------------------------------------------------------------

        if product in self.PRODUCT_TEAMS:

            team = self.PRODUCT_TEAMS[product]

            reason = (
                f"The ticket is associated with {product}, "
                f"so it should be handled by the {team}."
            )

            if urgency:
                reason += (
                    f" Classified urgency is {urgency}."
                )

            logger.info(
                "Routing decision | product={} | team={}",
                product,
                team,
            )

            return RoutingDecision(
                recommended_team=team,
                routing_reason=reason,
            )

        # --------------------------------------------------------------
        # 3. Category-based routing
        # --------------------------------------------------------------

        category_team = self.CATEGORY_TEAMS.get(
            normalized_category
        )

        if category_team:
            reason = (
                f"No specific product or KB domain was "
                f"identified, so routing is based on the "
                f"'{normalized_category}' issue category."
            )

            logger.info(
                "Category-based routing | category={} | team={}",
                normalized_category,
                category_team,
            )

            return RoutingDecision(
                recommended_team=category_team,
                routing_reason=reason,
            )

        # --------------------------------------------------------------
        # 4. Safe fallback
        # --------------------------------------------------------------

        reason = (
            "The ticket could not be confidently associated "
            "with a specific product, KB domain, or routing "
            "category. It is therefore routed to Technical "
            "Support for initial investigation."
        )

        logger.warning(
            "Using default routing | team={}",
            self.DEFAULT_TEAM,
        )

        return RoutingDecision(
            recommended_team=self.DEFAULT_TEAM,
            routing_reason=reason,
        )

    # ------------------------------------------------------------------
    # KB source detection
    # ------------------------------------------------------------------

    def _route_from_kb_source(
        self,
        kb_source: str,
    ) -> str | None:
        """
        Determine whether a retrieved KB source represents
        a cross-product support domain.

        Product KB files intentionally do not route here;
        they are handled by product-based routing.
        """

        if not kb_source:
            return None

        source = kb_source.lower()

        # Billing & Plans
        if (
            "billing/billing-and-plans.md" in source
            or "billing & plans" in source
        ):
            return self.KB_DOMAIN_TEAMS[
                "billing"
            ]

        # Onboarding
        if (
            "onboarding/onboarding-guide.md" in source
            or "onboarding" in source
        ):
            return self.KB_DOMAIN_TEAMS[
                "onboarding"
            ]

        # Authentication & SSO
        if (
            "troubleshooting/authentication-sso.md"
            in source
            or "authentication & sso" in source
            or "authentication-sso" in source
        ):
            return self.KB_DOMAIN_TEAMS[
                "authentication & sso"
            ]

        # Performance & Integrations
        #
        # This is intentionally NOT mapped directly to a
        # separate team. If the product is known, product
        # routing above should handle it. If the product is
        # unknown, category routing/fallback handles it.
        if (
            "troubleshooting/performance-and-integrations.md"
            in source
            or "performance & integrations" in source
            or "performance-and-integrations" in source
        ):
            return None

        return None