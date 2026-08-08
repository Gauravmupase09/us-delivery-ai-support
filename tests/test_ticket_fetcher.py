from app.services.ticket_fetcher import TicketFetcher


ticket_fetcher = TicketFetcher()


# Test 1: dataset loaded
tickets = ticket_fetcher.get_all_tickets()

assert len(tickets) == 500

print(f"Loaded {len(tickets)} tickets")


# Test 2: existing ticket
ticket = ticket_fetcher.get_ticket("TKT-10042")

assert ticket is not None
assert ticket["ticket_id"] == "TKT-10042"

print("Found ticket:", ticket["ticket_id"])
print("Subject:", ticket["subject"])


# Test 3: missing ticket
missing_ticket = ticket_fetcher.get_ticket("TKT-99999")

assert missing_ticket is None

print("Missing ticket handled correctly")