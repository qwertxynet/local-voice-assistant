"""Phone pairing: one-time codes shown on the laptop, long-lived per-phone tokens.

- A code is 6 digits, valid for 5 minutes, works once, and dies after 5 wrong tries.
- A token is 32 random bytes. Only its SHA-256 is stored (data/phone_devices.json), so the
  file alone can't be used to get in.
- Revoking a phone deletes its entry; the hub then closes that phone's connection.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

CODE_TTL_S = 300
MAX_TRIES = 5


@dataclass
class Device:
    id: str
    name: str
    login: str          # Tailscale account it paired from
    token_hash: str
    created: float
    last_seen: float = 0.0


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class PairingBook:
    def __init__(self, path: Path, clock=time.time):
        self.path = Path(path)
        self.clock = clock
        self._lock = threading.Lock()
        self._code: str | None = None
        self._code_expires = 0.0
        self._tries = 0
        self.devices: dict[str, Device] = {}
        self._load()

    # -- codes ---------------------------------------------------------------------
    def new_code(self) -> str:
        with self._lock:
            self._code = f"{secrets.randbelow(1_000_000):06d}"
            self._code_expires = self.clock() + CODE_TTL_S
            self._tries = 0
            return self._code

    def code_left_s(self) -> int:
        with self._lock:
            if not self._code:
                return 0
            return max(0, int(self._code_expires - self.clock()))

    def cancel_code(self) -> None:
        with self._lock:
            self._code = None

    def pair(self, code: str, name: str, login: str) -> tuple[str | None, str]:
        """Returns (token, message). Token is None when refused."""
        code = "".join(ch for ch in str(code) if ch.isdigit())
        with self._lock:
            if not self._code or self.clock() > self._code_expires:
                self._code = None
                return None, "No pairing code is active. On the laptop: Phone › Pair a phone."
            if not hmac.compare_digest(code, self._code):
                self._tries += 1
                if self._tries >= MAX_TRIES:
                    self._code = None
                    return None, "Too many wrong codes. Make a new one on the laptop."
                return None, f"Wrong code ({MAX_TRIES - self._tries} tries left)."
            self._code = None
            token = secrets.token_urlsafe(32)
            dev = Device(id=secrets.token_hex(4), name=(name or "Phone").strip()[:40] or "Phone",
                         login=login, token_hash=_hash(token), created=self.clock())
            self.devices[dev.id] = dev
            self._save()
            return token, f"Paired as {dev.name}."

    # -- tokens ----------------------------------------------------------------------
    def check(self, token: str) -> Device | None:
        if not token:
            return None
        h = _hash(token)
        with self._lock:
            for d in self.devices.values():
                if hmac.compare_digest(d.token_hash, h):
                    d.last_seen = self.clock()
                    return d
        return None

    def touch_save(self) -> None:
        with self._lock:
            self._save()

    def revoke(self, device_id: str) -> bool:
        with self._lock:
            gone = self.devices.pop(device_id, None)
            if gone:
                self._save()
            return gone is not None

    def list(self) -> list[Device]:
        with self._lock:
            return sorted(self.devices.values(), key=lambda d: d.created)

    # -- file --------------------------------------------------------------------------
    def _load(self) -> None:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            self.devices = {d["id"]: Device(**d) for d in raw.get("devices", [])}
        except (OSError, ValueError, TypeError, KeyError):
            self.devices = {}

    def _save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"devices": [asdict(d) for d in self.devices.values()]}, indent=1),
                       encoding="utf-8")
        try:
            tmp.chmod(0o600)
        except OSError:
            pass
        tmp.replace(self.path)
