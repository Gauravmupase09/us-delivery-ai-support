import json
from pathlib import Path
from typing import Any
from datetime import datetime, timedelta, timezone


class TicketFetcher:
    """Service for loading and retrieving support tickets."""

    def __init__(self, data_path: str = "data/tickets.json"):
        self.data_path = Path(data_path)
        self._tickets = self._load_tickets()

    def _load_tickets(self) -> list[dict[str, Any]]:
        """Load tickets from the JSON dataset."""
        if not self.data_path.exists():
            raise FileNotFoundError(
                f"Ticket dataset not found: {self.data_path}"
            )

        with self.data_path.open("r", encoding="utf-8") as file:
            return json.load(file)

    def get_all_tickets(self) -> list[dict[str, Any]]:
        """Return all tickets."""
        return self._tickets

    def get_ticket(self, ticket_id: str) -> dict[str, Any] | None:
        """Return a ticket by ticket ID."""
        for ticket in self._tickets:
            if ticket.get("ticket_id") == ticket_id:
                return ticket

        return None

    
    def get_account_tickets(
        self,
        account_id: str,
        days: int = 90,
        reference_date: datetime | None = None,
    ) -> list[dict[str, Any]]:
        """
        Return tickets belonging to an account within the
        specified number of days from the reference date.

        If no reference date is supplied, use the latest
        ticket creation date in the dataset.
        """

        """
        For the synthetic assignment dataset, the 90-day window is
        anchored to the latest ticket date when no reference date is
        provided. This keeps the analysis relative to the dataset
        rather than the current calendar date.
        """
        
        if reference_date is None:
            dates = [
                datetime.fromisoformat(
                    ticket["created_at"].replace("Z", "+00:00")
                )
                for ticket in self._tickets
                if ticket.get("created_at")
            ]

            if not dates:
                return []

            reference_date = max(dates)

        if reference_date.tzinfo is None:
            reference_date = reference_date.replace(tzinfo=timezone.utc)

        cutoff_date = reference_date - timedelta(days=days)

        account_tickets = []

        for ticket in self._tickets:
            if ticket.get("account_id") != account_id:
                continue

            created_at = ticket.get("created_at")

            if not created_at:
                continue

            ticket_date = datetime.fromisoformat(
                created_at.replace("Z", "+00:00")
            )

            if cutoff_date <= ticket_date <= reference_date:
                account_tickets.append(ticket)

        return account_tickets