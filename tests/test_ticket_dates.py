import json
from datetime import datetime


with open("data/tickets.json", "r", encoding="utf-8") as file:
    tickets = json.load(file)


dates = []

for ticket in tickets:
    created_at = ticket.get("created_at")

    if created_at:
        dt = datetime.fromisoformat(
            created_at.replace("Z", "+00:00")
        )
        dates.append(dt)


dates.sort()

print(f"Total tickets: {len(tickets)}")
print(f"Tickets with created_at: {len(dates)}")
print(f"Earliest ticket: {dates[0]}")
print(f"Latest ticket: {dates[-1]}")