"""Use throwaway credentials and never connect tests to the Compose database."""

import os
import secrets

os.environ["DATABASE_URL"] = "sqlite://"
os.environ["APP_USER"] = "test-student"
os.environ["APP_PASSWORD"] = secrets.token_hex(12)
os.environ["JWT_SECRET"] = secrets.token_hex(32)
