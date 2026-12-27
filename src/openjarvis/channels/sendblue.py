"""SendBlue channel — iMessage/SMS API adapter.

Sends and receives iMessages (blue bubbles!) and SMS via the SendBlue API.
The agent gets a dedicated phone number; users text that number to interact.

API reference: https://docs.sendblue.com/api-v2/
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import time
from typing import Any, Dict, Iterable, List, Optional

from openjarvis.channels._stubs import (
    BaseChannel,
    ChannelHandler,
    ChannelMessage,
    ChannelStatus,
)
from openjarvis.core.events import EventBus, EventType
from openjarvis.core.registry import ChannelRegistry

logger = logging.getLogger(__name__)

_API_BASE = "https://api.sendblue.co"

# Oldest (or most future-dated) signature accepted, per SendBlue's docs.
_SIGNATURE_TOLERANCE_SECONDS = 300


def verify_signature(secret: str, header: str, body: bytes) -> bool:
    """Check an ``X-Sendblue-Signature`` header against the raw request body.

    The header is ``t=<unix_timestamp>,v1=<hex>``, where ``v1`` is the
    HMAC-SHA256 of ``<timestamp>.<raw body>`` keyed with the webhook secret.
    Fails closed on an empty secret, a malformed header or a stale timestamp.
    """
    if not secret:
        return False
    parts = [p.strip().partition("=") for p in header.split(",")]
    timestamp = next((v for k, _, v in parts if k == "t"), "")
    signatures = [v for k, _, v in parts if k == "v1"]
    if not (timestamp.isascii() and timestamp.isdigit() and len(timestamp) <= 12):
        return False
    if abs(time.time() - int(timestamp)) > _SIGNATURE_TOLERANCE_SECONDS:
        return False
    expected = hmac.new(
        secret.encode("utf-8"), timestamp.encode("ascii") + b"." + body, hashlib.sha256
    ).hexdigest()
    return any(
        hmac.compare_digest(expected.encode("ascii"), sig.encode("utf-8"))
        for sig in signatures
    )


def _normalize_number(number: str) -> str:
    """Reduce a phone number to ``+<digits>`` so formatting never matters."""
    digits = "".join(c for c in number if c.isascii() and c.isdigit())
    return f"+{digits}" if digits else ""


@ChannelRegistry.register("sendblue")
class SendBlueChannel(BaseChannel):
    """SendBlue iMessage/SMS channel adapter.

    Parameters
    ----------
    api_key_id:
        SendBlue API key ID.  Falls back to ``SENDBLUE_API_KEY_ID`` env var.
    api_secret_key:
        SendBlue API secret key.  Falls back to ``SENDBLUE_API_SECRET_KEY``
        env var.
    from_number:
        The SendBlue phone number to send from (E.164 format).
        Falls back to ``SENDBLUE_FROM_NUMBER`` env var.
    webhook_secret:
        Secret for verifying incoming webhook requests.  Falls back to the
        ``SENDBLUE_WEBHOOK_SECRET`` env var.  Without it the webhook rejects
        every request.
    allowed_senders:
        Phone numbers (E.164) whose messages are answered.  Falls back to the
        comma-separated ``SENDBLUE_ALLOWED_SENDERS`` env var.  Without it no
        incoming message is processed.
    bus:
        Optional event bus for publishing channel events.
    """

    channel_id = "sendblue"

    def __init__(
        self,
        *,
        api_key_id: str = "",
        api_secret_key: str = "",
        from_number: str = "",
        webhook_secret: str = "",
        allowed_senders: Iterable[str] = (),
        bus: Optional[EventBus] = None,
    ) -> None:
        self._api_key_id = api_key_id or os.environ.get("SENDBLUE_API_KEY_ID", "")
        self._api_secret_key = api_secret_key or os.environ.get(
            "SENDBLUE_API_SECRET_KEY", ""
        )
        self._from_number = from_number or os.environ.get("SENDBLUE_FROM_NUMBER", "")
        self._webhook_secret = webhook_secret or os.environ.get(
            "SENDBLUE_WEBHOOK_SECRET", ""
        )
        senders = allowed_senders or os.environ.get(
            "SENDBLUE_ALLOWED_SENDERS", ""
        ).split(",")
        self._allowed_senders = frozenset(
            n for n in map(_normalize_number, senders) if n
        )
        self._bus = bus
        self._handlers: List[ChannelHandler] = []
        self._status = ChannelStatus.DISCONNECTED

    # -- connection lifecycle ---------------------------------------------------

    def connect(self) -> None:
        """Validate credentials and mark as connected."""
        if not self._api_key_id or not self._api_secret_key:
            logger.warning("No SendBlue API credentials configured")
            self._status = ChannelStatus.ERROR
            return
        self._status = ChannelStatus.CONNECTED

    def disconnect(self) -> None:
        """Mark as disconnected."""
        self._status = ChannelStatus.DISCONNECTED

    # -- send / receive --------------------------------------------------------

    def send(
        self,
        channel: str,
        content: str,
        *,
        conversation_id: str = "",
        metadata: Dict[str, Any] | None = None,
    ) -> bool:
        """Send an iMessage/SMS via SendBlue.

        Parameters
        ----------
        channel:
            Recipient phone number in E.164 format (e.g. "+15551234567").
        content:
            Message text to send.
        """
        if not self._api_key_id or not self._api_secret_key:
            logger.warning("Cannot send: no SendBlue credentials configured")
            return False

        try:
            import httpx

            payload: Dict[str, Any] = {
                "number": channel,
                "content": content,
            }
            if self._from_number:
                payload["from_number"] = self._from_number

            resp = httpx.post(
                f"{_API_BASE}/api/send-message",
                headers={
                    "sb-api-key-id": self._api_key_id,
                    "sb-api-secret-key": self._api_secret_key,
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=30.0,
            )
            if resp.status_code < 300:
                self._publish_sent(channel, content, conversation_id)
                return True
            logger.warning(
                "SendBlue API returned status %d: %s",
                resp.status_code,
                resp.text[:200],
            )
            return False
        except Exception:
            logger.debug("SendBlue send failed", exc_info=True)
            return False

    def handle_webhook(self, payload: Dict[str, Any]) -> None:
        """Process an incoming webhook payload from SendBlue.

        Expected fields: from_number, content, to_number, message_handle,
        is_outbound, status, service.
        """
        if payload.get("is_outbound", False):
            return  # Ignore outbound status callbacks

        from_number = payload.get("from_number", "")
        content = payload.get("content", "")
        message_handle = payload.get("message_handle", "")

        if not from_number or not content:
            return

        msg = ChannelMessage(
            channel="sendblue",
            sender=from_number,
            content=content,
            message_id=message_handle,
        )

        for handler in self._handlers:
            try:
                handler(msg)
            except Exception:
                logger.exception("Handler failed for SendBlue message")

        if self._bus is not None:
            self._bus.publish(
                EventType.CHANNEL_MESSAGE_RECEIVED,
                {
                    "channel": "sendblue",
                    "sender": from_number,
                    "content": content,
                    "message_id": message_handle,
                    "service": payload.get("service", ""),
                },
            )

    def status(self) -> ChannelStatus:
        """Return the current connection status."""
        return self._status

    def list_channels(self) -> List[str]:
        """Return available channel identifiers."""
        return ["sendblue"]

    def on_message(self, handler: ChannelHandler) -> None:
        """Register a callback for incoming messages."""
        self._handlers.append(handler)

    # -- properties ------------------------------------------------------------

    @property
    def from_number(self) -> str:
        """The SendBlue phone number this channel sends from."""
        return self._from_number

    @property
    def api_key_id(self) -> str:
        return self._api_key_id

    @property
    def api_secret_key(self) -> str:
        return self._api_secret_key

    @property
    def webhook_secret(self) -> str:
        return self._webhook_secret

    def is_allowed_sender(self, number: str) -> bool:
        """Whether messages from *number* may reach the agent."""
        return _normalize_number(number) in self._allowed_senders

    # -- internal helpers -------------------------------------------------------

    def _publish_sent(self, channel: str, content: str, conversation_id: str) -> None:
        """Publish a CHANNEL_MESSAGE_SENT event on the bus."""
        if self._bus is not None:
            self._bus.publish(
                EventType.CHANNEL_MESSAGE_SENT,
                {
                    "channel": "sendblue",
                    "recipient": channel,
                    "content": content,
                    "conversation_id": conversation_id,
                },
            )


__all__ = ["SendBlueChannel"]
