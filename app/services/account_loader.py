import json
from pathlib import Path
from typing import Any


class AccountLoader:
    """Service for loading and retrieving customer accounts."""

    def __init__(self, data_path: str = "data/accounts.json"):
        self.data_path = Path(data_path)
        self._accounts = self._load_accounts()

    def _load_accounts(self) -> list[dict[str, Any]]:
        """Load accounts from the JSON dataset."""
        if not self.data_path.exists():
            raise FileNotFoundError(
                f"Account dataset not found: {self.data_path}"
            )

        with self.data_path.open("r", encoding="utf-8") as file:
            return json.load(file)

    def get_all_accounts(self) -> list[dict[str, Any]]:
        """Return all accounts."""
        return self._accounts

    def get_account(self, account_id: str) -> dict[str, Any] | None:
        """Return an account by account ID."""
        for account in self._accounts:
            if account.get("account_id") == account_id:
                return account

        return None