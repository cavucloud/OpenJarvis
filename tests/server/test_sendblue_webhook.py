"""Integration tests for the SendBlue webhook endpoint.

Tests the /webhooks/sendblue route, health check endpoint, and the
full flow from incoming webhook -> bridge -> agent -> send response.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import time
from unittest.mock import MagicMock

import pytest

pytest.importorskip("fastapi", reason="openjarvis[server] not installed")

from fastapi import FastAPI  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402

from openjarvis.core.registry import ChannelRegistry  # noqa: E402

SENDER = "+19127130720"


def _signature(body: bytes, secret: str = "testsecret", ts: int | None = None) -> str:
    ts = int(time.time()) if ts is None else ts
    mac = hmac.new(secret.encode(), f"{ts}.".encode() + body, hashlib.sha256)
    return f"t={ts},v1={mac.hexdigest()}"


class SignedClient(TestClient):
    """TestClient that signs JSON posts the way SendBlue does."""

    def post(self, url, *, json, **kwargs):  # noqa: A002
        import json as _json

        body = _json.dumps(json).encode()
        headers = {"x-sendblue-signature": _signature(body)}
        return super().post(url, content=body, headers=headers, **kwargs)


@pytest.fixture(autouse=True)
def _register_sendblue():
    if not ChannelRegistry.contains("sendblue"):
        from openjarvis.channels.sendblue import SendBlueChannel

        ChannelRegistry.register_value("sendblue", SendBlueChannel)


@pytest.fixture
def mock_bridge():
    bridge = MagicMock()
    bridge.handle_incoming.return_value = "Here are your results..."
    return bridge


@pytest.fixture
def sendblue_channel():
    from openjarvis.channels.sendblue import SendBlueChannel

    ch = SendBlueChannel(
        api_key_id="test_key",
        api_secret_key="test_secret",
        from_number="+15551234567",
        # Webhooks fail closed without a secret and a sender allowlist.
        webhook_secret="testsecret",
        allowed_senders=[SENDER],
    )
    ch.connect()
    return ch


@pytest.fixture
def webhook_app(mock_bridge, sendblue_channel):
    from openjarvis.server.webhook_routes import create_webhook_router

    app = FastAPI()
    router = create_webhook_router(
        bridge=mock_bridge,
        sendblue_channel=sendblue_channel,
    )
    app.include_router(router)
    return app


@pytest.fixture
def client(webhook_app):
    # Signs every post so message-handling tests reach the bridge; fail-closed
    # behavior is covered separately below.
    return SignedClient(webhook_app)


# ---------------------------------------------------------------------------
# Webhook endpoint
# ---------------------------------------------------------------------------


class TestSendBlueWebhook:
    def test_incoming_message_returns_200(self, client):
        resp = client.post(
            "/webhooks/sendblue",
            json={
                "from_number": "+19127130720",
                "to_number": "+15551234567",
                "content": "Hello Jarvis",
                "message_handle": "msg-001",
                "is_outbound": False,
                "status": "RECEIVED",
                "service": "iMessage",
            },
        )
        assert resp.status_code == 200

    def test_only_the_answer_is_sent(self, client, sendblue_channel, monkeypatch):
        sent = []
        monkeypatch.setattr(
            sendblue_channel, "send", lambda to, body, **kw: sent.append(body) or True
        )
        client.post(
            "/webhooks/sendblue",
            json={"from_number": SENDER, "content": "Hello Jarvis"},
        )
        deadline = time.time() + 5
        while not sent and time.time() < deadline:
            time.sleep(0.01)
        assert sent == ["Here are your results..."]

    def test_outbound_status_callback_ignored(self, client, mock_bridge):
        resp = client.post(
            "/webhooks/sendblue",
            json={
                "from_number": "+15551234567",
                "content": "Sent message",
                "is_outbound": True,
            },
        )
        assert resp.status_code == 200
        mock_bridge.handle_incoming.assert_not_called()

    def test_empty_content_ignored(self, client, mock_bridge):
        resp = client.post(
            "/webhooks/sendblue",
            json={
                "from_number": "+19127130720",
                "content": "",
                "is_outbound": False,
            },
        )
        assert resp.status_code == 200
        mock_bridge.handle_incoming.assert_not_called()

    def test_missing_from_number_ignored(self, client, mock_bridge):
        resp = client.post(
            "/webhooks/sendblue",
            json={
                "content": "Hello",
                "is_outbound": False,
            },
        )
        assert resp.status_code == 200
        mock_bridge.handle_incoming.assert_not_called()

    @pytest.mark.parametrize(
        "make_header",
        [
            lambda body: "",
            lambda body: "garbage",
            lambda body: _signature(body, secret="wrong"),
            lambda body: _signature(body + b" "),
            lambda body: _signature(body, ts=int(time.time()) - 301),
            lambda body: _signature(body, ts=int(time.time()) + 301),
            lambda body: _signature(body).replace("t=", "t=-"),
            lambda body: _signature(body).split(",")[0],
        ],
    )
    def test_bad_signature_is_rejected(self, webhook_app, mock_bridge, make_header):
        body = json.dumps({"from_number": SENDER, "content": "Hello"}).encode()
        resp = TestClient(webhook_app).post(
            "/webhooks/sendblue",
            content=body,
            headers={"x-sendblue-signature": make_header(body)},
        )
        assert resp.status_code == 403
        mock_bridge.handle_incoming.assert_not_called()

    def test_unlisted_sender_is_ignored(self, client, mock_bridge, sendblue_channel):
        sendblue_channel.send = MagicMock()
        resp = client.post(
            "/webhooks/sendblue",
            json={"from_number": "+15550000000", "content": "Hi", "is_outbound": False},
        )
        assert resp.status_code == 200
        mock_bridge.handle_incoming.assert_not_called()
        sendblue_channel.send.assert_not_called()

    def test_signed_non_object_is_rejected(self, client):
        assert client.post("/webhooks/sendblue", json=["x"]).status_code == 400

    def test_no_bridge_returns_200(self, sendblue_channel):
        """When no bridge exists, webhook should not crash."""
        from openjarvis.server.webhook_routes import create_webhook_router

        app = FastAPI()
        router = create_webhook_router(bridge=None, sendblue_channel=sendblue_channel)
        app.include_router(router)
        c = SignedClient(app)

        resp = c.post(
            "/webhooks/sendblue",
            json={
                "from_number": "+19127130720",
                "content": "Hello",
                "is_outbound": False,
            },
        )
        assert resp.status_code == 200

    def test_no_secret_configured_is_rejected(self, mock_bridge):
        """Fail closed: a channel without a webhook_secret rejects all posts."""
        from openjarvis.channels.sendblue import SendBlueChannel
        from openjarvis.server.webhook_routes import create_webhook_router

        ch = SendBlueChannel(api_key_id="k", api_secret_key="s", from_number="+1555")
        ch.connect()
        app = FastAPI()
        router = create_webhook_router(bridge=mock_bridge, sendblue_channel=ch)
        app.include_router(router)
        c = TestClient(app)

        resp = c.post(
            "/webhooks/sendblue",
            json={"from_number": "+19127130720", "content": "Hi", "is_outbound": False},
        )
        assert resp.status_code == 403
        mock_bridge.handle_incoming.assert_not_called()


# ---------------------------------------------------------------------------
# Env wiring: texts reach the server's own agent
# ---------------------------------------------------------------------------

_ENV = {
    "SENDBLUE_API_KEY_ID": "k",
    "SENDBLUE_API_SECRET_KEY": "s",
    "SENDBLUE_FROM_NUMBER": "+15551234567",
    "SENDBLUE_WEBHOOK_SECRET": "testsecret",
    "SENDBLUE_ALLOWED_SENDERS": "+1 (912) 713-0720, +15557654321",
}


class TestSendBlueEnvWiring:
    @pytest.fixture
    def make_app(self, monkeypatch, tmp_path):
        from openjarvis.agents._stubs import AgentResult
        from openjarvis.server import session_store
        from openjarvis.server.app import create_app

        monkeypatch.setattr(session_store, "get_config_dir", lambda: tmp_path)

        def _make(env):
            for name in _ENV:
                monkeypatch.delenv(name, raising=False)
            for name, value in env.items():
                monkeypatch.setenv(name, value)
            engine = MagicMock()
            engine.engine_id = "mock"
            agent = MagicMock()
            agent.agent_id = "orchestrator"
            agent._model = "test-model"
            agent.run.side_effect = lambda text, context=None: AgentResult(
                content=f"answer to {text}", turns=1
            )
            app = create_app(engine, "test-model", agent=agent, webhook_config={"x": 1})
            return app, agent

        return _make

    def test_text_is_answered_by_the_server_agent(self, make_app):
        app, agent = make_app(_ENV)
        sent = []
        app.state.sendblue_channel.send = lambda to, text, **kw: sent.append((to, text))
        with SignedClient(app) as c:
            for text in ("first", "second"):
                resp = c.post(
                    "/webhooks/sendblue",
                    json={"from_number": SENDER, "content": text, "is_outbound": False},
                )
                assert resp.status_code == 200
                deadline = time.time() + 10
                while (SENDER, f"answer to {text}") not in sent:
                    assert time.time() < deadline, sent
                    time.sleep(0.02)

        # The second turn carries the first exchange as real conversation history.
        prior = agent.run.call_args.kwargs["context"].conversation.messages
        assert [(m.role.value, m.content) for m in prior] == [
            ("user", "first"),
            ("assistant", "answer to first"),
        ]

    @pytest.mark.parametrize("name", sorted(_ENV))
    def test_incomplete_env_is_not_wired(self, make_app, name):
        app, _ = make_app({k: v for k, v in _ENV.items() if k != name})
        assert getattr(app.state, "sendblue_channel", None) is None


# ---------------------------------------------------------------------------
# Health endpoint (requires agent_manager_routes)
# ---------------------------------------------------------------------------


class TestSendBlueHealth:
    @pytest.fixture
    def health_app(self, sendblue_channel):
        app = FastAPI()
        app.state.sendblue_channel = sendblue_channel
        app.state.channel_bridge = MagicMock()
        app.state.channel_bridge._channels = {"sendblue": sendblue_channel}

        from openjarvis.server.agent_manager_routes import (
            create_agent_manager_router,
        )

        mgr = MagicMock()
        mgr.list_agents.return_value = []
        routers = create_agent_manager_router(mgr)
        sendblue_router = routers[4]  # 5th element is sendblue_router
        app.include_router(sendblue_router)
        return app

    def test_health_ready(self, health_app):
        c = TestClient(health_app)
        resp = c.get("/v1/channels/sendblue/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["channel_connected"] is True
        assert data["bridge_wired"] is True
        assert data["ready"] is True

    def test_health_not_ready(self):
        app = FastAPI()
        # No sendblue_channel or bridge on state

        from openjarvis.server.agent_manager_routes import (
            create_agent_manager_router,
        )

        mgr = MagicMock()
        mgr.list_agents.return_value = []
        routers = create_agent_manager_router(mgr)
        sendblue_router = routers[4]
        app.include_router(sendblue_router)

        c = TestClient(app)
        resp = c.get("/v1/channels/sendblue/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["ready"] is False
