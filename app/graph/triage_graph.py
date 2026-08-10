from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph
from loguru import logger

from app.agents.prompts import (
    CLASSIFICATION_PROMPT,
    FINAL_REASONING_PROMPT,
    FIRST_RESPONSE_PROMPT,
    KB_REASONING_PROMPT,
    build_retrieval_context,
)
from app.agents.routing import SupportRouter
from app.agents.schemas import (
    KnowledgeBaseMatch,
    ResponseDraft,
    TicketClassification,
)
from app.graph.state import TriageState
from app.llm.llm_factory import get_llm
from app.rag.retriever import KnowledgeBaseRetriever
from app.rag.vector_store import KnowledgeBaseVectorStore


class SupportTriageGraph:
    """LangGraph workflow for intelligent support-ticket triage."""

    def __init__(self) -> None:
        self.llm = get_llm()

        self.vector_store = KnowledgeBaseVectorStore()
        self.vector_store.initialize()

        self.retriever = KnowledgeBaseRetriever(
            vector_store=self.vector_store
        )

        self.router = SupportRouter()

        self.graph = self._build_graph()

    # ------------------------------------------------------------------
    # Graph construction
    # ------------------------------------------------------------------

    def _build_graph(self):
        """Build and compile the support-ticket triage graph."""

        builder = StateGraph(TriageState)

        builder.add_node(
            "classify_ticket",
            self.classify_ticket,
        )

        builder.add_node(
            "retrieve_kb",
            self.retrieve_kb,
        )

        builder.add_node(
            "analyze_kb",
            self.analyze_kb,
        )

        builder.add_node(
            "final_reasoning",
            self.final_reasoning,
        )

        builder.add_node(
            "route",
            self.route,
        )

        builder.add_node(
            "generate_reply",
            self.generate_reply,
        )

        builder.add_edge(
            START,
            "classify_ticket",
        )

        builder.add_edge(
            "classify_ticket",
            "retrieve_kb",
        )

        builder.add_edge(
            "retrieve_kb",
            "analyze_kb",
        )

        builder.add_edge(
            "analyze_kb",
            "final_reasoning",
        )

        builder.add_edge(
            "final_reasoning",
            "route",
        )

        builder.add_edge(
            "route",
            "generate_reply",
        )

        builder.add_edge(
            "generate_reply",
            END,
        )

        return builder.compile()

    # ------------------------------------------------------------------
    # Nodes
    # ------------------------------------------------------------------

    def classify_ticket(
        self,
        state: TriageState,
    ) -> dict[str, Any]:
        """Classify the incoming support ticket."""

        ticket = state["ticket"]

        prompt = CLASSIFICATION_PROMPT.format(
            ticket_id=ticket.get("ticket_id", ""),
            subject=ticket.get("subject", ""),
            body=ticket.get("body", ""),
        )

        logger.info(
            "Classifying ticket: {}",
            ticket.get("ticket_id"),
        )

        response = self.llm.with_structured_output(
            TicketClassification
        ).invoke(prompt)

        logger.success(
            "Ticket classified | ticket_id={} | "
            "product={} | category={} | urgency={}",
            ticket.get("ticket_id"),
            response.product_area,
            response.category.value,
            response.urgency.value,
        )

        return {
            "classification": response,
        }

    def retrieve_kb(
        self,
        state: TriageState,
    ) -> dict[str, Any]:
        """Retrieve relevant knowledge-base evidence."""

        ticket = state["ticket"]

        query = (
            f"{ticket.get('subject', '')}\n"
            f"{ticket.get('body', '')}"
        ).strip()

        logger.info(
            "Retrieving KB evidence | ticket_id={}",
            ticket.get("ticket_id"),
        )

        results = self.retriever.retrieve(
            query,
            top_k=5,
        )

        logger.success(
            "KB retrieval complete | ticket_id={} | results={}",
            ticket.get("ticket_id"),
            len(results),
        )

        return {
            "retrieved_results": results,
        }

    def analyze_kb(
        self,
        state: TriageState,
    ) -> dict[str, Any]:
        """Analyze whether retrieved KB evidence matches the ticket."""

        ticket = state["ticket"]

        retrieved_context = build_retrieval_context(
            state["retrieved_results"]
        )

        prompt = KB_REASONING_PROMPT.format(
            ticket_id=ticket.get("ticket_id", ""),
            subject=ticket.get("subject", ""),
            body=ticket.get("body", ""),
            retrieved_context=retrieved_context,
        )

        logger.info(
            "Analyzing KB evidence | ticket_id={}",
            ticket.get("ticket_id"),
        )

        response = self.llm.with_structured_output(
            KnowledgeBaseMatch
        ).invoke(prompt)

        logger.success(
            "KB analysis complete | ticket_id={} | matched={}",
            ticket.get("ticket_id"),
            response.matched,
        )

        return {
            "knowledge_base_match": response,
        }

    def final_reasoning(
        self,
        state: TriageState,
    ) -> dict[str, Any]:
        """Produce the final grounded ticket classification."""

        ticket = state["ticket"]

        retrieved_context = build_retrieval_context(
            state["retrieved_results"]
        )

        initial_classification = state["classification"]
        kb_analysis = state["knowledge_base_match"]

        prompt = FINAL_REASONING_PROMPT.format(
            ticket_id=ticket.get("ticket_id", ""),
            subject=ticket.get("subject", ""),
            body=ticket.get("body", ""),
            initial_classification=(
                initial_classification.model_dump_json(
                    indent=2
                )
            ),
            kb_analysis=(
                kb_analysis.model_dump_json(
                    indent=2
                )
            ),
            retrieved_context=retrieved_context,
        )

        logger.info(
            "Running final reasoning | ticket_id={}",
            ticket.get("ticket_id"),
        )

        response = self.llm.with_structured_output(
            TicketClassification
        ).invoke(prompt)

        logger.success(
            "Final reasoning complete | ticket_id={} | "
            "product={} | category={} | urgency={}",
            ticket.get("ticket_id"),
            response.product_area,
            response.category.value,
            response.urgency.value,
        )

        return {
            "classification": response,
        }

    def route(
        self,
        state: TriageState,
    ) -> dict[str, Any]:
        """Route the ticket to the appropriate responder team."""

        classification = state["classification"]
        kb_match = state["knowledge_base_match"]

        routing = self.router.route(
            product_area=classification.product_area,
            category=classification.category.value,
            kb_match=kb_match.matched,
            kb_source=kb_match.relevant_document,
            urgency=classification.urgency.value,
        )

        logger.success(
            "Ticket routed | team={}",
            routing.recommended_team,
        )

        return {
            "routing": routing,
        }

    def generate_reply(
        self,
        state: TriageState,
    ) -> dict[str, Any]:
        """Generate the customer-facing first response."""

        ticket = state["ticket"]

        retrieved_context = build_retrieval_context(
            state["retrieved_results"]
        )

        classification = state["classification"]

        prompt = FIRST_RESPONSE_PROMPT.format(
            ticket_id=ticket.get("ticket_id", ""),
            subject=ticket.get("subject", ""),
            body=ticket.get("body", ""),
            classification=(
                classification.model_dump_json(
                    indent=2
                )
            ),
            retrieved_context=retrieved_context,
        )

        logger.info(
            "Generating first response | ticket_id={}",
            ticket.get("ticket_id"),
        )

        response = self.llm.with_structured_output(
            ResponseDraft
        ).invoke(prompt)

        logger.success(
            "First response generated | ticket_id={}",
            ticket.get("ticket_id"),
        )

        return {
            "response": response,
        }

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def invoke(
        self,
        ticket: dict[str, Any],
    ) -> TriageState:
        """Run the complete triage workflow."""

        initial_state: TriageState = {
            "ticket": ticket,
            "classification": None,
            "retrieved_results": [],
            "knowledge_base_match": None,
            "routing": None,
            "response": None,
        }

        return self.graph.invoke(initial_state)