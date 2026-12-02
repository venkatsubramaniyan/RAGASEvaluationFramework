import socket

import pytest

import utils.token_estimator as token_estimator


class _OfflineEncoding:
    def encode(self, text: str, disallowed_special=()):
        return [
            text[index:index + 4]
            for index in range(0, len(text), 4)
        ]

    def decode(self, tokens):
        return "".join(tokens)


def _encoding_for_model(model: str) -> _OfflineEncoding:
    if model == "unknown-model":
        raise KeyError(model)
    return _OfflineEncoding()


@pytest.fixture(autouse=True)
def isolate_non_live_tests(request, monkeypatch):
    if request.node.get_closest_marker("live") is not None:
        return

    connect = socket.socket.connect

    def offline_connect(sock, address):
        if isinstance(address, tuple) and address[0] in ("127.0.0.1", "::1"):
            return connect(sock, address)
        raise AssertionError("External network is disabled")

    monkeypatch.setattr(socket.socket, "connect", offline_connect)
    token_estimator.get_encoding.cache_clear()
    monkeypatch.setattr(
        token_estimator.tiktoken,
        "encoding_for_model",
        _encoding_for_model,
    )
    monkeypatch.setattr(
        token_estimator.tiktoken,
        "get_encoding",
        lambda _name: _OfflineEncoding(),
    )
    yield
    token_estimator.get_encoding.cache_clear()
