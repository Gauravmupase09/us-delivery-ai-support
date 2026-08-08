from app.services.ticket_fetcher import TicketFetcher


ticket_fetcher = TicketFetcher()

account_id = "ACC-3336"

tickets = ticket_fetcher.get_account_tickets(
    account_id=account_id,
    days=90,
)


print(f"Account: {account_id}")
print(f"Tickets in last 90 days: {len(tickets)}")


for ticket in tickets:
    print(
        ticket["ticket_id"],
        "|",
        ticket["created_at"],
        "|",
        ticket["subject"],
    )


assert all(
    ticket["account_id"] == account_id
    for ticket in tickets
)

print("Account-ticket filtering works correctly")