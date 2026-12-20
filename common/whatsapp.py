"""Config-driven WhatsApp alert client for railway elephant crossing."""

from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import yaml
from pydantic import BaseModel, Field

LOGGER = logging.getLogger(__name__)


class MetaCloudConfig(BaseModel):
    phone_number_id: str = ""
    access_token: str = ""
    api_version: str = "v20.0"


class TwilioConfig(BaseModel):
    account_sid: str = ""
    auth_token: str = ""
    from_number: str = "whatsapp:+14155238886"


class CallMeBotConfig(BaseModel):
    api_key: str = ""


class WebhookConfig(BaseModel):
    url: str = ""
    auth_header: str = ""


class WhatsAppConfig(BaseModel):
    enabled: bool = False
    provider: str = "dry_run"
    recipients: list[str] = Field(default_factory=list)
    cooldown_s: float = 15.0
    notify_events: list[str] = Field(
        default_factory=lambda: [
            "elephant_on_track",
            "elephant_enter_danger_zone",
            "elephant_crossing",
            "collision_risk_high",
            "train_approaching",
        ]
    )
    meta_cloud: MetaCloudConfig = Field(default_factory=MetaCloudConfig)
    twilio: TwilioConfig = Field(default_factory=TwilioConfig)
    callmebot: CallMeBotConfig = Field(default_factory=CallMeBotConfig)
    webhook: WebhookConfig = Field(default_factory=WebhookConfig)
    log_path: str = "data/db/whatsapp_alerts.jsonl"


def load_whatsapp_config(path: str | Path = "configs/whatsapp.yaml") -> WhatsAppConfig:
    """Load WhatsApp configuration from YAML."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        return WhatsAppConfig()
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    section = data.get("whatsapp", data) if isinstance(data, dict) else {}
    return WhatsAppConfig.model_validate(section or {})


def save_whatsapp_config(cfg: WhatsAppConfig, path: str | Path = "configs/whatsapp.yaml") -> None:
    """Persist WhatsApp configuration to YAML."""
    cfg_path = Path(path)
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"whatsapp": cfg.model_dump()}
    cfg_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def format_alert_message(
    event_type: str,
    detail: dict[str, Any] | None = None,
    zone: str | None = None,
    track_id: int | None = None,
    ts: float | None = None,
) -> str:
    """Format a clear industrial railway elephant-crossing WhatsApp alert."""
    info = detail or {}
    stamp = datetime.fromtimestamp(ts or time.time()).strftime("%Y-%m-%d %H:%M:%S")
    elephant_id = info.get("elephant_id") or (f"ID {track_id}" if track_id is not None else "Herd")
    elephants_total = info.get("elephants", info.get("elephant_count"))
    on_track = info.get("elephants_on_track")
    train_state = info.get("train_state", "unknown")
    train_speed = info.get("train_speed_kmh")
    risk = str(info.get("risk_level") or ("HIGH" if "track" in event_type or "high" in event_type else "WARNING")).upper()

    lines = [
        f"[ELEPHANT CROSSING ALERT - {risk}]",
        f"Event: {event_type.replace('_', ' ').title()}",
        f"Subject: {elephant_id} | Elephant",
        f"Zone: {zone or info.get('zone') or 'railway_corridor'}",
    ]
    if elephants_total is not None:
        lines.append(f"Total Elephants: {elephants_total}" + (f" (On Track: {on_track})" if on_track is not None else ""))
    if train_state != "unknown" or train_speed is not None:
        speed_txt = f" ({train_speed:.1f} km/h)" if isinstance(train_speed, (int, float)) and train_speed > 0 else ""
        lines.append(f"Train: {train_state}{speed_txt}")
    lines.append(f"Time: {stamp}")
    return "\n".join(lines)


class WhatsAppNotifier:
    """Thread-safe WhatsApp dispatcher with cooldown and local audit log."""

    def __init__(self, config_path: str | Path = "configs/whatsapp.yaml") -> None:
        self.config_path = Path(config_path)
        self._lock = threading.RLock()
        self.cfg = load_whatsapp_config(self.config_path)
        self._last_sent: dict[str, float] = {}

    def reload(self) -> WhatsAppConfig:
        with self._lock:
            self.cfg = load_whatsapp_config(self.config_path)
            return self.cfg

    def update(self, patch: dict[str, Any]) -> WhatsAppConfig:
        with self._lock:
            merged = self.cfg.model_dump()
            for key, value in patch.items():
                if isinstance(value, dict) and isinstance(merged.get(key), dict):
                    merged[key].update(value)
                else:
                    merged[key] = value
            self.cfg = WhatsAppConfig.model_validate(merged)
            save_whatsapp_config(self.cfg, self.config_path)
            return self.cfg

    def should_notify(self, event_type: str, key: str = "") -> bool:
        with self._lock:
            if event_type not in self.cfg.notify_events:
                return False
            now = time.time()
            dedup_key = f"{event_type}:{key}"
            last = self._last_sent.get(dedup_key, 0.0)
            if now - last < max(1.0, float(self.cfg.cooldown_s)):
                return False
            self._last_sent[dedup_key] = now
            return True

    def _append_log(self, record: dict[str, Any]) -> None:
        log_file = Path(self.cfg.log_path)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with log_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def history(self, limit: int = 50) -> list[dict[str, Any]]:
        log_file = Path(self.cfg.log_path)
        if not log_file.is_file():
            return []
        lines = log_file.read_text(encoding="utf-8").splitlines()
        out: list[dict[str, Any]] = []
        for line in lines[-limit:]:
            try:
                out.append(json.loads(line))
            except Exception:
                continue
        return list(reversed(out))

    def send(
        self,
        message: str,
        event_type: str = "manual_test",
        detail: dict[str, Any] | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        """Dispatch or log a WhatsApp alert depending on config."""
        with self._lock:
            cfg = self.cfg
        recipients = [r.strip() for r in cfg.recipients if str(r).strip()]
        record: dict[str, Any] = {
            "ts": round(time.time(), 3),
            "event_type": event_type,
            "provider": cfg.provider,
            "enabled": cfg.enabled,
            "recipients": recipients,
            "message": message,
            "detail": detail or {},
            "status": "logged_dry_run",
            "error": None,
        }
        if (not cfg.enabled and not force) or cfg.provider == "dry_run" or not recipients:
            if cfg.enabled and not recipients:
                record["status"] = "skipped_no_recipients"
            self._append_log(record)
            return record

        errors: list[str] = []
        sent_count = 0
        try:
            with httpx.Client(timeout=15.0) as client:
                for recipient in recipients:
                    ok, err = self._send_one(client, cfg, recipient, message, record)
                    if ok:
                        sent_count += 1
                    elif err:
                        errors.append(f"{recipient}: {err}")
        except Exception as exc:
            errors.append(str(exc))

        record["status"] = "sent" if sent_count > 0 and not errors else "partial" if sent_count > 0 else "failed"
        record["error"] = "; ".join(errors) if errors else None
        self._append_log(record)
        return record

    def _send_one(
        self,
        client: httpx.Client,
        cfg: WhatsAppConfig,
        recipient: str,
        message: str,
        record: dict[str, Any],
    ) -> tuple[bool, str | None]:
        provider = cfg.provider.lower()
        if provider == "meta_cloud":
            if not cfg.meta_cloud.phone_number_id or not cfg.meta_cloud.access_token:
                return False, "meta_cloud phone_number_id or access_token missing"
            url = f"https://graph.facebook.com/{cfg.meta_cloud.api_version}/{cfg.meta_cloud.phone_number_id}/messages"
            resp = client.post(
                url,
                headers={"Authorization": f"Bearer {cfg.meta_cloud.access_token}"},
                json={
                    "messaging_product": "whatsapp",
                    "to": recipient.lstrip("+"),
                    "type": "text",
                    "text": {"body": message},
                },
            )
            return (resp.status_code < 400, None if resp.status_code < 400 else resp.text[:200])
        if provider == "twilio":
            if not cfg.twilio.account_sid or not cfg.twilio.auth_token:
                return False, "twilio credentials missing"
            url = f"https://api.twilio.com/2010-04-01/Accounts/{cfg.twilio.account_sid}/Messages.json"
            to_num = recipient if recipient.startswith("whatsapp:") else f"whatsapp:{recipient}"
            resp = client.post(
                url,
                auth=(cfg.twilio.account_sid, cfg.twilio.auth_token),
                data={"From": cfg.twilio.from_number, "To": to_num, "Body": message},
            )
            return (resp.status_code < 400, None if resp.status_code < 400 else resp.text[:200])
        if provider == "callmebot":
            if not cfg.callmebot.api_key:
                return False, "callmebot api_key missing"
            resp = client.get(
                "https://api.callmebot.com/whatsapp.php",
                params={"phone": recipient, "text": message, "apikey": cfg.callmebot.api_key},
            )
            return (resp.status_code < 400, None if resp.status_code < 400 else resp.text[:200])
        if provider == "webhook":
            if not cfg.webhook.url:
                return False, "webhook url missing"
            headers = {"Authorization": cfg.webhook.auth_header} if cfg.webhook.auth_header else {}
            resp = client.post(
                cfg.webhook.url,
                headers=headers,
                json={"recipient": recipient, "message": message, "detail": record.get("detail", {})},
            )
            return (resp.status_code < 400, None if resp.status_code < 400 else resp.text[:200])
        return False, f"unknown provider {cfg.provider}"
