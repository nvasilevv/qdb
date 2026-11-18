"""Adapts the ``credentials=`` argument of :class:`qdb.Arctic` for the engine, which calls a
zero-argument callable returning ``(access_key, secret_key, session_token, expiry)`` with
the expiry in seconds since the Unix epoch.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

Fetched = tuple[str, str, str | None, float | None]


def credential_callback(credentials: Any) -> Callable[[], Fetched]:
    """The callable the engine polls, for a session-like object or a user callable."""
    get_credentials = getattr(credentials, "get_credentials", None)
    if callable(get_credentials):
        return lambda: _from_session(get_credentials)
    if callable(credentials):
        return lambda: _from_callable(credentials)
    raise TypeError(
        "credentials must be a boto3.Session (or another object with get_credentials()) "
        "or a callable returning (access_key, secret_key, session_token, expiry), "
        f"not {type(credentials).__name__}"
    )


def _from_session(get_credentials: Callable[[], Any]) -> Fetched:
    provider = get_credentials()
    if provider is None:
        raise ValueError("the session found no AWS credentials")
    if hasattr(provider, "refresh_needed"):
        # botocore renews refreshable credentials inside get_frozen_credentials(), from any
        # thread. Read first, the expiry is never later than that of the credentials returned.
        expiry = getattr(provider, "_expiry_time", None)
    else:
        # Static keys: asking again for every request would only return the same ones.
        expiry = datetime.max.replace(tzinfo=UTC)
    frozen = provider.get_frozen_credentials()
    return (frozen.access_key, frozen.secret_key, frozen.token, _timestamp(expiry))


def _from_callable(fetch: Callable[[], Any]) -> Fetched:
    access_key, secret_key, token, expiry = fetch()
    return (access_key, secret_key, token, _timestamp(expiry))


def _timestamp(expiry: datetime | None) -> float | None:
    if expiry is None:
        return None
    if expiry.tzinfo is None:
        raise ValueError("the credential expiry must be timezone-aware")
    return expiry.timestamp()
