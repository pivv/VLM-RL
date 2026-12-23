from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from threading import Thread

import pytest

from play.share import ShareHandler


@pytest.fixture
def gateway():
    with ThreadingHTTPServer(("127.0.0.1", 0), ShareHandler) as http:
        http.public_host = "test.example"
        http.keys = {"mahjong": "alpha", "dalmuti": "beta"}
        worker = Thread(target=http.serve_forever, args=(0.02,))
        worker.start()
        try:
            yield http.server_port
        finally:
            http.shutdown()
            worker.join()


@pytest.mark.parametrize(
    ("path", "method", "headers", "expected"),
    [
        ("/", "GET", {}, 404),
        ("/mahjong/beta/app.js", "GET", {}, 404),
        ("/dalmuti/beta/../files", "GET", {}, 404),
        ("/mahjong/alpha/tiles/../../files", "GET", {}, 404),
        ("/mahjong/alpha/", "GET", {"Host": "elsewhere.example"}, 403),
        ("/dalmuti/beta/", "GET", {"X-Forwarded-Proto": "http"}, 403),
        ("/mahjong/alpha/api", "POST", {"Origin": "https://other.example"}, 403),
        ("/dalmuti/beta/api", "POST", {"Content-Type": "text/plain"}, 415),
        ("/mahjong/alpha", "GET", {}, 307),
    ],
)
def test_share_rejects_unexpected_requests(gateway, path, method, headers, expected):
    client = HTTPConnection("127.0.0.1", gateway, timeout=3)
    default = {
        "Host": "test.example",
        "X-Forwarded-Proto": "https",
        "Origin": "https://test.example",
    }
    try:
        client.request(method, path, headers=default | headers)
        assert client.getresponse().status == expected
    finally:
        client.close()
