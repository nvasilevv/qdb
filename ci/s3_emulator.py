"""S3 emulator for CI: moto's S3 app served by waitress.

moto's own `moto_server` answers every request with `Connection: close`, so each request
opens a new TCP connection. On Windows runners, whose ephemeral port range is small and
whose TIME_WAIT is long, request-heavy tests then run out of ports ("error sending
request"). waitress keeps connections alive, like real S3 and R2 do.

Usage: python ci/s3_emulator.py [port]
"""

import sys

from moto.moto_server.werkzeug_app import DomainDispatcherApplication, create_backend_app
from waitress import serve

app = DomainDispatcherApplication(create_backend_app)


def with_raw_uri(environ, start_response):
    # moto reads the undecoded request path from RAW_URI (set by werkzeug); waitress
    # provides it as REQUEST_URI. Without it, percent-encoded keys are decoded twice.
    environ.setdefault("RAW_URI", environ.get("REQUEST_URI", ""))
    return app(environ, start_response)


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    serve(with_raw_uri, host="127.0.0.1", port=port, threads=16)
