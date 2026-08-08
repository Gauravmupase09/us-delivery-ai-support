from app.services.account_loader import AccountLoader


account_loader = AccountLoader()


# Test 1: dataset loaded
accounts = account_loader.get_all_accounts()

assert len(accounts) == 50

print(f"Loaded {len(accounts)} accounts")


# Test 2: existing account
account = account_loader.get_account("ACC-3336")

assert account is not None
assert account["account_id"] == "ACC-3336"

print("Found account:", account["account_id"])
print("Company:", account["company"])
print("Health:", account["health_status"])


# Test 3: missing account
missing_account = account_loader.get_account("ACC-9999")

assert missing_account is None

print("Missing account handled correctly")