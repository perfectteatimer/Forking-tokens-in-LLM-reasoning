"""The local demo has one account. Only its identifier goes into the JWT."""

import os
from datetime import UTC, datetime, timedelta
from secrets import compare_digest
from typing import Annotated

import jwt
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .schemas import Login, Token

username = os.environ["APP_USER"]
password = os.environ["APP_PASSWORD"]
secret = os.environ["JWT_SECRET"]
if not username or not password or len(secret.encode()) < 32:
    raise RuntimeError("Set APP_USER, APP_PASSWORD and a JWT_SECRET of at least 32 bytes")

bearer = HTTPBearer(auto_error=False)


def unauthorized():
    return HTTPException(
        401, "Invalid credentials or token", headers={"WWW-Authenticate": "Bearer"}
    )


def login(data: Login) -> Token:
    supplied = data.password.get_secret_value()
    if data.username != username or not compare_digest(supplied.encode(), password.encode()):
        raise unauthorized()
    expires = datetime.now(UTC) + timedelta(minutes=30)
    token = jwt.encode({"sub": username, "exp": expires}, secret, algorithm="HS256")
    return Token(access_token=token)


def current_user(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> str:
    if credentials is None:
        raise unauthorized()
    try:
        claims = jwt.decode(
            credentials.credentials,
            secret,
            algorithms=["HS256"],
            options={"require": ["sub", "exp"]},
        )
    except jwt.InvalidTokenError:
        raise unauthorized() from None
    if claims["sub"] != username:
        raise unauthorized()
    return claims["sub"]
