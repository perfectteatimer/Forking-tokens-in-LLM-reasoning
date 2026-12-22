"""Generate local credentials once. Existing .env files are never overwritten."""

import secrets
from pathlib import Path

root = Path(__file__).resolve().parents[1]
env = root / ".env"
if env.exists():
    raise SystemExit(".env already exists. Keep it to reuse the current database.")

with env.open("x", encoding="utf-8") as file:
    env.chmod(0o600)
    for line in (root / ".env.example").read_text().splitlines():
        if line.endswith("="):
            line += secrets.token_hex(32)
        print(line, file=file)
print("Created .env. Use APP_USER and APP_PASSWORD to sign in.")
