"""Adapts the ``credentials=`` argument of :class:`qdb.Arctic` for the engine.

The engine calls a zero-argument callable returning
``(access_key, secret_key, session_token, expiry)`` with the expiry in seconds since the
Unix epoch, keeps the result, and calls again five minutes before the expiry (before every
request when the expiry is ``None``).
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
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
    frozen, expiry = None, None
    for _ in range(2):
        # botocore renews refreshable credentials inside get_frozen_credentials(), from any
        # thread. The expiry is only trusted when it was the same before and after: paired
        # with a later expiry, old credentials would be used past their end.
        before = getattr(provider, "_expiry_time", None)
        get_frozen = getattr(provider, "get_frozen_credentials", None)
        frozen = get_frozen() if callable(get_frozen) else provider
        expiry = getattr(provider, "_expiry_time", None)
        if before == expiry:
            break
    else:
        expiry = None
    return (frozen.access_key, frozen.secret_key, frozen.token, _timestamp(expiry))


def _from_callable(fetch: Callable[[], Any]) -> Fetched:
    fetched = fetch()
    try:
        access_key, secret_key, token, expiry = fetched
    except (TypeError, ValueError) as e:
        raise TypeError(
            "the credentials callable must return (access_key, secret_key, session_token, expiry)"
        ) from e
    return (access_key, secret_key, token, _timestamp(expiry))


def _timestamp(expiry: datetime | None) -> float | None:
    if expiry is None:
        return None
    if not isinstance(expiry, datetime):
        raise TypeError(f"the credential expiry must be a datetime or None, not {expiry!r}")
    if expiry.tzinfo is None:
        raise ValueError("the credential expiry must be timezone-aware")
    return expiry.timestamp()
