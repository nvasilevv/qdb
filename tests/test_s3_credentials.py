"""``qdb.Arctic(uri, credentials=...)``: S3 credentials supplied and renewed by Python."""

import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from email.utils import formatdate
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from urllib.parse import parse_qs, unquote, urlsplit
from xml.sax.saxutils import escape

import pandas as pd
import pytest

import qdb
from qdb._credentials import credential_callback
from qdb.exceptions import StorageException


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def _begin(self) -> tuple[str, dict[str, list[str]]]:
        """Record who signed the request; return its object key and query."""
        signed_by = re.search(r"Credential=([^/]+)/", self.headers.get("Authorization", ""))
        self.server.signed.append(
            (signed_by and signed_by.group(1), self.headers.get("x-amz-security-token"))
        )
        url = urlsplit(self.path)
        _bucket, _, key = unquote(url.path).lstrip("/").partition("/")
        return key, parse_qs(url.query, keep_blank_values=True)

    def _expired(self) -> bool:
        """Reject the request as S3 rejects an expired session token: by echoing it."""
        token = self.headers.get("x-amz-security-token")
        if token not in self.server.expired:
            return False
        self._reply(
            400,
            '<?xml version="1.0" encoding="UTF-8"?>\n<Error><Code>ExpiredToken</Code>'
            "<Message>The provided token has expired.</Message>"
            f"<Token-0>{token}</Token-0><RequestId>7R2M0KQ1Y0ZJ4E6A</RequestId>"
            "<HostId>kB1rZt2Yq0mFJx8n3s=</HostId></Error>".encode(),
        )
        return True

    def _reply(self, status: int, body: bytes = b"", **headers: str) -> None:
        self.send_response(status)
        for name, value in headers.items():
            self.send_header(name.replace("_", "-"), value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status: int, code: str) -> None:
        self._reply(status, f"<Error><Code>{code}</Code></Error>".encode())

    def do_PUT(self):
        key, _ = self._begin()
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if self._expired():
            return
        with self.server.lock:
            self.server.objects[key] = body
        self._reply(200, ETag='"etag"')

    def do_GET(self):
        if self.path == "/container-credentials":
            self.server.container_requests.append(self.headers.get("Authorization"))
            expiry = datetime.now(UTC) + timedelta(hours=1)
            document = {
                "AccessKeyId": "CONTAINERKEY",
                "SecretAccessKey": "secret",
                "Token": "container-token",
                "Expiration": expiry.strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
            return self._reply(200, json.dumps(document).encode())
        key, query = self._begin()
        with self.server.lock:
            if "list-type" in query:
                prefix = query.get("prefix", [""])[0]
                contents = "".join(
                    f"<Contents><Key>{escape(k)}</Key><Size>{len(v)}</Size>"
                    '<LastModified>2026-01-01T00:00:00.000Z</LastModified><ETag>"etag"</ETag>'
                    "</Contents>"
                    for k, v in sorted(self.server.objects.items())
                    if k.startswith(prefix)
                )
                listing = f"<ListBucketResult><IsTruncated>false</IsTruncated>{contents}"
                return self._reply(200, f"{listing}</ListBucketResult>".encode())
            body = self.server.objects.get(key)
        if body is None:
            return self._error(404, "NoSuchKey")
        self._reply(200, body, ETag='"etag"', Last_Modified=formatdate(usegmt=True))


@pytest.fixture
def s3():
    """Just enough of S3 for one library, recording the credentials of every request as
    ``(access_key, session_token)`` in ``signed``. Session tokens in ``expired`` are
    rejected."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.objects, server.signed, server.lock = {}, [], threading.Lock()
    server.expired, server.container_requests = set(), []
    server.uri = (
        f"s3://bucket/prefix?region=us-east-1&allow_http=true"
        f"&endpoint=http://127.0.0.1:{server.server_address[1]}"
    )
    thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()
    thread.join()


class Issuer:
    """A credentials callable: each call issues ``KEY<n>`` / ``token-<n>``, valid for
    ``lifetime``."""

    def __init__(self, lifetime: timedelta | None):
        self.lifetime = lifetime
        self.issued = 0
        self.threads = set()

    def __call__(self):
        self.issued += 1
        self.threads.add(threading.get_ident())
        expiry = None if self.lifetime is None else datetime.now(UTC) + self.lifetime
        return (f"KEY{self.issued}", "secret", f"token-{self.issued}", expiry)


def _round_trip(arctic: qdb.Arctic) -> None:
    lib = arctic.create_library("lib")
    lib.write("sym", pd.DataFrame({"a": [1, 2]}))
    lib.append("sym", pd.DataFrame({"a": [3]}))
    lib.append("sym", pd.DataFrame({"a": [4]}))
    assert lib.read("sym").data["a"].tolist() == [1, 2, 3, 4]


def test_requests_are_signed_with_the_supplied_credentials(s3):
    issuer = Issuer(timedelta(hours=1))
    _round_trip(qdb.Arctic(s3.uri, credentials=issuer))
    assert len(s3.signed) > 10
    assert set(s3.signed) == {("KEY1", "token-1")}
    # Far from their expiry, the credentials are kept: one call for the whole job, made
    # from an engine thread while this one waits without the GIL.
    assert issuer.issued == 1
    assert issuer.threads.isdisjoint({threading.get_ident()})


def test_a_session_supplies_the_credentials(s3):
    class Session:
        """The part of ``boto3.Session`` that is used."""

        def __init__(self):
            self.frozen = 0
            self._expiry_time = datetime.now(UTC) + timedelta(hours=1)

        def get_credentials(self):
            return self

        def refresh_needed(self):
            return False

        def get_frozen_credentials(self):
            self.frozen += 1
            return SimpleNamespace(access_key="SESSIONKEY", secret_key="s", token="session-token")

    session = Session()
    _round_trip(qdb.Arctic(s3.uri, credentials=session))
    assert set(s3.signed) == {("SESSIONKEY", "session-token")}
    assert session.frozen == 1


def test_botocore_refreshable_credentials_are_renewed_through_botocore():
    credentials = pytest.importorskip("botocore.credentials")
    refreshes = []

    def refresh():
        refreshes.append(datetime.now(UTC))
        n = len(refreshes)
        return {
            "access_key": f"KEY{n}",
            "secret_key": "secret",
            "token": f"token-{n}",
            # The first set is about to expire, so botocore renews it on the next use.
            "expiry_time": (refreshes[-1] + timedelta(minutes=1 if n == 1 else 60)).isoformat(),
        }

    provider = credentials.RefreshableCredentials.create_from_metadata(
        metadata=refresh(), refresh_using=refresh, method="test"
    )
    fetch = credential_callback(SimpleNamespace(get_credentials=lambda: provider))
    access_key, _, token, expiry = fetch()
    assert (access_key, token) == ("KEY2", "token-2")
    # The expiry read before the renewal is earlier than that of the new credentials, so
    # the engine asks again and gets theirs.
    assert expiry == pytest.approx((refreshes[0] + timedelta(minutes=1)).timestamp(), abs=1)
    access_key, _, _, expiry = fetch()
    assert access_key == "KEY2"
    assert expiry == pytest.approx((refreshes[1] + timedelta(minutes=60)).timestamp(), abs=1)

    static = credentials.Credentials("STATIC", "secret")
    fetch = credential_callback(SimpleNamespace(get_credentials=lambda: static))
    # Static keys are fetched once: their expiry is as far away as it gets.
    assert fetch() == ("STATIC", "secret", None, datetime.max.replace(tzinfo=UTC).timestamp())


def test_an_expired_token_is_not_repeated_in_the_exception(s3):
    token = "IQoJb3JpZ2luX2VjEJr//////////wEaCXVzLWVhc3QtMSJHMEUCIQDf+Xk3/9aQ7mB2pZlE0yq8="
    s3.expired.add(token)
    stale = datetime.now(UTC) + timedelta(hours=1)
    arctic = qdb.Arctic(s3.uri, credentials=lambda: ("ASIAY34FZKBOKMUTVV7A", "s", token, stale))
    with pytest.raises(StorageException) as raised:
        arctic.create_library("lib")
    message = str(raised.value)
    assert "ExpiredToken" in message
    assert "<Token-0>***</Token-0>" in message
    assert token not in message


def test_a_failing_callable_fails_the_request_with_its_message(s3):
    def no_session():
        raise RuntimeError("the SSO session has ended")

    arctic = qdb.Arctic(s3.uri, credentials=no_session)
    with pytest.raises(StorageException, match="RuntimeError: the SSO session has ended"):
        arctic.create_library("lib")
    assert s3.signed == []


@pytest.mark.parametrize(
    ("returned", "message"),
    [
        (("k", "s", None, datetime(2030, 1, 1)), "timezone-aware"),
        (SimpleNamespace(get_credentials=lambda: None), "found no AWS credentials"),
    ],
    ids=["naive-expiry", "empty-session"],
)
def test_unusable_credentials_are_reported(s3, returned, message):
    source = returned if hasattr(returned, "get_credentials") else lambda: returned
    arctic = qdb.Arctic(s3.uri, credentials=source)
    with pytest.raises(StorageException, match=message):
        arctic.has_library("lib")


def test_python_threads_share_the_credentials(s3):
    # Engine threads call back into Python while several Python threads are inside the
    # engine: none of them may hold the GIL while it waits.
    issuer = Issuer(timedelta(minutes=4))
    arctic = qdb.Arctic(s3.uri, credentials=issuer)
    lib = arctic.create_library("lib")

    def work(n: int) -> list[int]:
        lib.write(f"sym{n}", pd.DataFrame({"a": [n, n + 1]}))
        return lib.read(f"sym{n}").data["a"].tolist()

    with ThreadPoolExecutor(8) as pool:
        results = [f.result(timeout=120) for f in [pool.submit(work, n) for n in range(16)]]
    assert results == [[n, n + 1] for n in range(16)]
    assert len(set(s3.signed)) == len(s3.signed), "credentials were reused"


def test_container_credentials_are_read_from_the_environment(s3, monkeypatch):
    # AWS CloudShell: an endpoint and its authorization token, and no static keys.
    for name in (
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_WEB_IDENTITY_TOKEN_FILE",
        "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI",
        "AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE",
    ):
        monkeypatch.delenv(name, raising=False)
    endpoint = parse_qs(urlsplit(s3.uri).query)["endpoint"][0]
    monkeypatch.setenv("AWS_CONTAINER_CREDENTIALS_FULL_URI", f"{endpoint}/container-credentials")
    monkeypatch.setenv("AWS_CONTAINER_AUTHORIZATION_TOKEN", "cloudshell-token")
    _round_trip(qdb.Arctic(s3.uri))
    assert set(s3.signed) == {("CONTAINERKEY", "container-token")}
    # Fetched once with the token, then kept until close to the expiry.
    assert s3.container_requests == ["cloudshell-token"]
    # Keys in the URI still come first.
    qdb.Arctic(f"{s3.uri}&access_key_id=URIKEY&secret_access_key=s").has_library("lib")
    assert s3.signed[-1] == ("URIKEY", None)


def test_credentials_are_for_s3_only():
    with pytest.raises(StorageException, match="only supported for s3://"):
        qdb.Arctic("mem://", credentials=Issuer(None))
    with pytest.raises(StorageException, match="both in the URI and by a credential source"):
        qdb.Arctic("s3://b?region=r&access_key_id=a&secret_access_key=s", credentials=Issuer(None))
    with pytest.raises(TypeError, match=r"boto3\.Session"):
        qdb.Arctic("s3://b?region=r", credentials=("key", "secret"))
