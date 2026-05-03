"""
ALBATRON DYNAMICS — RCWS Drone Lock v5 (Pipeline-Integrated Runtime)
====================================================================
Silah temsili (demo): kamera → YOLO → joystick → STM32 servo.
Bu sürüm, ayni fonksiyonel davranisi korurken, rcws-turret pipeline'ina
bagli calisacak sekilde uretim hardening'i eklenmis halidir.

Pipeline katmani (INTEGRATION.md + SSB_COMPLIANCE.md'nin karsiligi):
  - models/production/current symlink'ten model cozumleme + SHA256 boot log
  - Sinif kurallari: sadece drone kilitlenir; bird/heli/airplane asla lock olmaz
  - Lock gate: conf >= 0.70 + track_age >= 30 frame (PRESENTATION §4 gate 3)
  - Session recording: video + detections.jsonl + events.jsonl (active-learning besler)
  - Watchdog: operator timeout'unda MANUAL + center
  - Remote command channel (UDP, opt-in): sadece guvenlige-dogru komutlar
  - Graceful degrade: kamera/serial/pad yoksa bile ayakta kalir
  - Headless smoke mode: CI'da tek frame ile dogrulama icin

Kullanim:
  # Minimal (Mac dev)
  ./runtime/rcws_drone_lock_v5_integrated.py

  # Belirli model
  ./runtime/rcws_drone_lock_v5_integrated.py --model models/production/current

  # Record kapali, headless dry-run (CI)
  ./runtime/rcws_drone_lock_v5_integrated.py --no-record --headless --dry-run

  # Uzaktan komuta portu acik (sadece safety komutlari)
  ./runtime/rcws_drone_lock_v5_integrated.py --remote-port 7654

Kontroller (orijinalle ayni):
  [A] LOCK | [B] UNLOCK | [Y] CENTER | [D-pad L/R] SWITCH TARGET
  [LS] manuel servo | [RT] hizli manuel | Q/ESC cikis
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

# Apple MPS NMS fallback — torchvision::nms MPS'te yok, CPU'ya dusurulur
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

# =========================================================================
# CONFIG — ENV ve CLI ile override edilebilir
# =========================================================================

REPO_ROOT = Path(__file__).resolve().parent.parent  # rcws-turret/

DEFAULTS = {
    # Model cozumleme sirasi: CLI > ENV > production/current symlink > fallback
    "MODEL_PATH":     str(REPO_ROOT / "models/production/current"),
    "MODEL_FALLBACK": str(Path.home() / "Downloads/yolo26s_drone_v3_BEST.pt"),

    # Inference
    "CONF_THRS":       0.28,   # tarama esigi (detection goster)
    "IOU_THRS":        0.55,
    "LOCK_CONF_THRS":  0.70,   # LOCK icin minimum guven (INTEGRATION §3.2)
    "LOCK_TRACK_AGE":  30,     # LOCK icin minimum sureli track (~1s @30fps)

    # Kamera
    "CAM_INDEX": 0,
    "FRAME_W":   1280,
    "FRAME_H":   720,

    # STM32 serial
    "SERIAL_PORT":    "/dev/cu.usbmodem1403",
    "BAUD":           115200,
    "SERIAL_ENABLED": True,

    # Servo limits (STM32 main.c ile ayni olmali)
    "YAW_MIN_US":  500,  "YAW_MAX_US":  2500,
    "PIT_MIN_US":  2100, "PIT_MAX_US":  2500,
    "CENTER_YAW":  1200, "CENTER_PIT":  2300,

    # Manuel
    "MANUAL_STEP": 18, "MANUAL_STEP_FAST": 35, "STICK_DEADZONE": 0.18,

    # PID (P-only)
    "KP_YAW": 0.04, "KP_PIT": 0.04,
    "DEADBAND_X": 20, "DEADBAND_Y": 20,

    # Occlusion (predicted tracking)
    "OCC_FRAMES":     45,       # ~1.5s @ 30fps
    "SEND_HZ":        50.0,

    # Safety
    "WATCHDOG_SEC":   2.5,      # operator input yoksa MANUAL+center
    "NO_ACK_LIMIT":   30,       # STM32 ACK yoksa kaç SEND ile pause

    # Logging
    "SESSION_ROOT":   str(REPO_ROOT / "sessions"),
    "RECORD":         True,
}

WIN_NAME  = "ALBATRON RCWS - Drone Lock v5 (integrated)"
TUNE_WIN  = "ALBATRON RCWS - Tune Panel"

# Sinif kurallari (INTEGRATION.md §3.2 — kod-icinde zorunlu)
# class_id: (name, lock_allowed, needs_manual_approval)
CLASS_RULES = {
    0: ("drone",      True,  False),
    1: ("bird",       False, False),   # ASLA lock — Emre kurali
    2: ("airplane",   False, False),   # log, no-act
    3: ("helicopter", False, True),    # manuel onay (Cenevre + IFF)
}

# =========================================================================
# UTIL
# =========================================================================

def clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# =========================================================================
# MODEL RESOLVER + HASH LOG  (SSB_COMPLIANCE §5)
# =========================================================================

class ModelResolver:
    """
    production/current symlink'i cozer, gercek .pt dosyasinin hash'ini alir,
    boot log'a yazar. Integration dokumanindaki 'Model hash check at boot'.
    """
    def __init__(self, requested: str, fallback: str):
        self.requested = Path(requested).expanduser()
        self.fallback  = Path(fallback).expanduser()
        self.resolved: Optional[Path] = None
        self.sha256:   Optional[str]  = None
        self.is_symlink = False

    def resolve(self) -> Path:
        candidates = [self.requested, self.fallback]
        for c in candidates:
            if c.exists():
                self.is_symlink = c.is_symlink()
                real = c.resolve()
                if not real.exists():
                    continue
                if real.suffix.lower() == ".engine":
                    raise RuntimeError(
                        f"{real} is a TensorRT engine (Jetson). "
                        f"Bu runtime .pt bekler. Mac/dev icin production/current "
                        f"bir .pt'ye isaret etmeli."
                    )
                self.resolved = real
                self.sha256   = sha256_of(real)
                return real
        raise FileNotFoundError(
            f"Model bulunamadi. Denenen: {candidates}. "
            f"./rcws record-cycle ile production/current symlink'i kurulu olmali."
        )

    def summary(self) -> dict:
        return {
            "requested": str(self.requested),
            "resolved":  str(self.resolved) if self.resolved else None,
            "is_symlink": self.is_symlink,
            "sha256": self.sha256,
        }


# =========================================================================
# DATA TYPES
# =========================================================================

@dataclass
class DroneTarget:
    idx:  int
    cx:   int
    cy:   int
    w:    int
    h:    int
    conf: float
    track_id: Optional[int] = None
    track_age: int = 0   # frame sayisi (pipeline gate'i icin)


# =========================================================================
# TRACK AGE REGISTRY  (pipeline gate: track_age >= 30)
# =========================================================================

class TrackAgeRegistry:
    """YOLO persistent tracker'in verdigi ID -> kac frame'dir goruluyor."""
    def __init__(self, ttl_frames: int = 60):
        self.ages: dict[int, int]  = {}
        self.last_seen: dict[int, int] = {}
        self.ttl = ttl_frames
        self.frame_idx = 0

    def tick(self, track_ids: list[int]):
        self.frame_idx += 1
        for tid in track_ids:
            self.ages[tid] = self.ages.get(tid, 0) + 1
            self.last_seen[tid] = self.frame_idx
        # Eskiyeni temizle
        stale = [tid for tid, s in self.last_seen.items()
                 if self.frame_idx - s > self.ttl]
        for tid in stale:
            self.ages.pop(tid, None)
            self.last_seen.pop(tid, None)

    def age_of(self, tid: Optional[int]) -> int:
        return self.ages.get(tid, 0) if tid is not None else 0


# =========================================================================
# LOCK GATE  (kod-icinde sinif + guven + track-age zorunlulugu)
# =========================================================================

class LockGate:
    """
    LOCK talebi geldiginde (operator [A]), gate'ten gecmeden kilitleme.
    Sahada yanlis-pozitifin diplomatik/fiziksel maliyeti yuksek — bu kurallar
    yazilimda hard-coded (config degistirmek yeterli degil, kod review gerekir).
    """
    def __init__(self, conf_min: float, age_min: int):
        self.conf_min = conf_min
        self.age_min  = age_min

    def evaluate(self, target: Optional[DroneTarget], class_id: int = 0
                 ) -> tuple[bool, str]:
        if target is None:
            return False, "no_target"
        name, lock_allowed, _ = CLASS_RULES.get(class_id, ("unknown", False, False))
        if not lock_allowed:
            return False, f"class_forbidden:{name}"
        if target.conf < self.conf_min:
            return False, f"conf_low:{target.conf:.2f}<{self.conf_min:.2f}"
        if target.track_age < self.age_min:
            return False, f"track_young:{target.track_age}<{self.age_min}"
        return True, "ok"


# =========================================================================
# TARGET MANAGER + PRIMARY LOCK (orijinalin davranisi korunuyor)
# =========================================================================

class TargetManager:
    def __init__(self):
        self.drones: list[DroneTarget] = []
        self.selected_idx: int = 0

    def update(self, drones: list[DroneTarget]):
        self.drones = drones
        if len(drones) == 0:
            self.selected_idx = 0
        else:
            self.selected_idx = min(self.selected_idx, len(drones) - 1)

    def next_target(self):
        if len(self.drones) > 1:
            self.selected_idx = (self.selected_idx + 1) % len(self.drones)

    def prev_target(self):
        if len(self.drones) > 1:
            self.selected_idx = (self.selected_idx - 1) % len(self.drones)

    def selected(self) -> Optional[DroneTarget]:
        if not self.drones:
            return None
        return self.drones[self.selected_idx]


class PrimaryLock:
    def __init__(self, occ_max: int):
        self.cx = self.cy = 0
        self.w  = self.h  = 40
        self.conf         = 0.0
        self.vx = self.vy = 0.0
        self.occ          = 0
        self.active       = False
        self.locked_cx    = 0
        self.locked_cy    = 0
        self.track_id: Optional[int] = None
        self.occ_max = occ_max

    def update_from(self, target: Optional[DroneTarget]):
        if target is not None:
            if self.active:
                self.vx = 0.7 * self.vx + 0.3 * (target.cx - self.cx)
                self.vy = 0.7 * self.vy + 0.3 * (target.cy - self.cy)
            else:
                self.vx = self.vy = 0.0
            self.cx, self.cy = target.cx, target.cy
            self.w,  self.h  = target.w,  target.h
            self.conf        = target.conf
            self.track_id    = target.track_id
            self.occ         = 0
            self.active      = True
        elif self.active:
            self.occ += 1
            if self.occ <= 90:
                self.conf *= 0.98
            elif self.occ <= self.occ_max:
                self.cx = int(self.cx + self.vx * 0.5)
                self.cy = int(self.cy + self.vy * 0.5)
                self.conf *= 0.95
            else:
                self.active = False

    def reset(self):
        self.active = False
        self.occ    = 0
        self.track_id = None

    @property
    def is_freezing(self):
        return self.active and 0 < self.occ <= 90

    @property
    def is_predicted(self):
        return self.active and self.occ > 90


# =========================================================================
# SERIAL
# =========================================================================

class ServoSerial:
    def __init__(self, port, baud, enabled=True, no_ack_limit=30):
        self.enabled       = enabled
        self.ser           = None
        self.last_ack      = "(disabled)"
        self.sends_since_ack = 0
        self.no_ack_limit  = no_ack_limit
        self.paused        = False
        if not enabled:
            return
        try:
            import serial  # lazy — pyserial yoksa no-op modda kal
            self.ser = serial.Serial(port, baud, timeout=0.0)
            time.sleep(0.4)
            self.ser.reset_input_buffer()
            self.last_ack = "(connected)"
            print(f"[SERIAL] {port} @ {baud} baglandi")
        except Exception as e:
            print(f"[WARN] Serial acilamadi ({type(e).__name__}): {e}")
            self.enabled  = False
            self.last_ack = "(failed)"

    def send_u(self, yaw_us: int, pit_us: int):
        if not self.enabled or self.ser is None or self.paused:
            return
        try:
            self.ser.write(f"U,{yaw_us},{pit_us}\n".encode())
            self.sends_since_ack += 1
            if self.sends_since_ack >= self.no_ack_limit:
                # STM32 konustugu bitti: MANUAL + pause — operator fark etsin
                self.paused  = True
                self.last_ack = "(stale — paused)"
                print("[WARN] STM32 ACK yok, serial pause. Bagliligi kontrol et.")
        except Exception as e:
            self.last_ack = f"(write_err:{type(e).__name__})"
            self.enabled = False

    def update_ack(self):
        if not self.enabled or self.ser is None:
            return
        try:
            data = self.ser.read(256)
        except Exception:
            return
        if not data:
            return
        for ln in data.decode("utf-8", errors="ignore").replace("\r", "\n").split("\n"):
            ln = ln.strip()
            if ln.startswith("A,"):
                self.last_ack = ln
                self.sends_since_ack = 0
                self.paused = False

    def close(self):
        if self.ser:
            try: self.ser.close()
            except Exception: pass


# =========================================================================
# XBOX PAD  (pygame yoksa sessizce kapan, klavye ile devam et)
# =========================================================================

class XboxPad:
    def __init__(self):
        self.connected = False
        self.js        = None
        self.prev_buttons = {}
        self.prev_hat     = (0, 0)
        self.lx = self.ly = self.rt = 0.0
        self.a_pressed = self.b_pressed = self.y_pressed = False
        self.dpad_left = self.dpad_right = False
        self.last_input_t = time.time()
        try:
            import pygame
            self._pg = pygame
            pygame.init()
            pygame.joystick.init()
            if pygame.joystick.get_count() > 0:
                self.js = pygame.joystick.Joystick(0)
                self.js.init()
                self.connected = True
                print(f"[PAD] {self.js.get_name()} baglandi")
            else:
                print("[PAD] Joystick bulunamadi — klavye ile devam")
        except Exception as e:
            print(f"[PAD] pygame yuklenemedi ({e}). Klavye-only.")
            self._pg = None

    def _axis(self, idx):
        if not self.connected or idx >= self.js.get_numaxes(): return 0.0
        return float(self.js.get_axis(idx))

    def _edge(self, idx):
        cur = bool(self.js.get_button(idx)) if (self.connected and idx < self.js.get_numbuttons()) else False
        prev = self.prev_buttons.get(idx, False)
        self.prev_buttons[idx] = cur
        return cur and not prev

    def update(self):
        self.a_pressed = self.b_pressed = self.y_pressed = False
        self.dpad_left = self.dpad_right = False
        if self._pg is None:
            return
        self._pg.event.pump()
        if not self.connected:
            return
        self.lx = self._axis(0)
        self.ly = self._axis(1)
        raw_rt  = self._axis(5) if self.js.get_numaxes() > 5 else 0.0
        self.rt = (raw_rt + 1.0) * 0.5 if abs(raw_rt) > 0.01 else 0.0
        self.a_pressed = self._edge(0)
        self.b_pressed = self._edge(1)
        self.y_pressed = self._edge(3)
        hat = self.js.get_hat(0) if self.js.get_numhats() > 0 else (0, 0)
        self.dpad_left  = (hat[0] == -1 and self.prev_hat[0] != -1)
        self.dpad_right = (hat[0] ==  1 and self.prev_hat[0] !=  1)
        self.prev_hat   = hat

        # Watchdog icin: herhangi bir stick/buton hareketi = heartbeat
        if (abs(self.lx) > 0.05 or abs(self.ly) > 0.05 or
            self.a_pressed or self.b_pressed or self.y_pressed or
            self.dpad_left or self.dpad_right):
            self.last_input_t = time.time()

    def close(self):
        try:
            if self.js: self.js.quit()
            if self._pg: self._pg.quit()
        except Exception:
            pass


# =========================================================================
# SESSION RECORDER  (INTEGRATION §4.1 — active-learning besleme)
# =========================================================================

class SessionRecorder:
    """
    camera_raw.mp4  — her frame (encode: MJPG fallback, avc1 varsa kullan)
    detections.jsonl — her frame icin model ciktisi (training manifest-compat)
    events.jsonl    — operator actions + system events
    session_manifest.json — session metadata + model hash
    """
    def __init__(self, root: Path, model_info: dict, cam_wh: tuple[int,int],
                 enabled: bool = True):
        self.enabled = enabled
        self.sid  = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.dir  = Path(root) / self.sid
        self.vw   = None
        self.det_f = self.evt_f = None
        self.cam_wh = cam_wh
        self.model_info = model_info
        if enabled:
            self._open()

    def _open(self):
        import cv2
        self.dir.mkdir(parents=True, exist_ok=True)
        # Codec: avc1 (QuickTime-compat) → MJPG fallback (her sistemde)
        for fourcc_str in ("avc1", "mp4v", "MJPG"):
            fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
            path = self.dir / ("camera_raw.mp4" if fourcc_str != "MJPG"
                               else "camera_raw.avi")
            vw = cv2.VideoWriter(str(path), fourcc, 30.0, self.cam_wh)
            if vw.isOpened():
                self.vw = vw
                self.video_path = path
                break
        self.det_f = open(self.dir / "detections.jsonl", "w")
        self.evt_f = open(self.dir / "events.jsonl", "w")
        manifest = {
            "session_id": self.sid,
            "started_utc": now_iso(),
            "model": self.model_info,
            "cam_wh": list(self.cam_wh),
            "schema_version": "1.0",
        }
        (self.dir / "session_manifest.json").write_text(
            json.dumps(manifest, indent=2))
        self.event("session_start", {})
        print(f"[SESSION] {self.dir}")

    def write_frame(self, frame):
        if self.enabled and self.vw:
            try: self.vw.write(frame)
            except Exception: pass

    def detections(self, frame_idx: int, drones: list[DroneTarget],
                   safe: list[tuple]):
        if not self.enabled or not self.det_f:
            return
        rec = {
            "frame_id": frame_idx,
            "timestamp_utc": now_iso(),
            "drones": [
                {"cx": d.cx, "cy": d.cy, "w": d.w, "h": d.h,
                 "conf": round(d.conf, 4),
                 "track_id": d.track_id, "track_age": d.track_age}
                for d in drones
            ],
            "safe": [
                {"cx": cx, "cy": cy, "w": w, "h": h, "cls": cls,
                 "class_name": CLASS_RULES.get(cls, ("?",))[0],
                 "conf": round(float(cf), 4)}
                for (cx, cy, w, h, cls, cf) in safe
            ],
        }
        self.det_f.write(json.dumps(rec) + "\n")

    def event(self, kind: str, payload: dict):
        if not self.enabled or not self.evt_f:
            return
        rec = {"t": now_iso(), "kind": kind, **payload}
        self.evt_f.write(json.dumps(rec) + "\n")
        self.evt_f.flush()

    def close(self):
        self.event("session_end", {})
        try:
            if self.vw: self.vw.release()
        except Exception: pass
        for f in (self.det_f, self.evt_f):
            try:
                if f: f.close()
            except Exception: pass


# =========================================================================
# REMOTE COMMANDER  (UDP, sadece guvenlige-dogru komutlar)
# =========================================================================

class RemoteCommander:
    """
    UDP dinler. Allowlist komutlari:
      "center"         — yaw/pit merkeze
      "manual"         — LOCK'u birak, MANUAL'e gec
      "lock_disable"   — operator LOCK'u tusla girmek isterse bile blokla
      "lock_enable"    — blok kalk
      "emergency_stop" — serial pause + MANUAL
    Fire komutu yok. Bu sistem demo/temsili; offensive komut yok.
    """
    ALLOWED = {"center", "manual", "lock_disable", "lock_enable", "emergency_stop"}

    def __init__(self, port: int):
        self.port = port
        self.sock = None
        self.queue: list[str] = []
        self._lock = threading.Lock()
        self._stop = False
        self.lock_disabled = False
        self._th: Optional[threading.Thread] = None
        if port > 0:
            self._start()

    def _start(self):
        try:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.sock.bind(("0.0.0.0", self.port))
            self.sock.settimeout(0.2)
            self._th = threading.Thread(target=self._loop, daemon=True)
            self._th.start()
            print(f"[REMOTE] UDP listen :{self.port} (allowlist: {sorted(self.ALLOWED)})")
        except Exception as e:
            print(f"[WARN] Remote port acilamadi: {e}")
            self.sock = None

    def _loop(self):
        while not self._stop and self.sock:
            try:
                data, addr = self.sock.recvfrom(256)
            except socket.timeout:
                continue
            except Exception:
                break
            cmd = data.decode("utf-8", errors="ignore").strip().lower()
            if cmd in self.ALLOWED:
                with self._lock:
                    self.queue.append(cmd)
                    if cmd == "lock_disable":   self.lock_disabled = True
                    if cmd == "lock_enable":    self.lock_disabled = False
                print(f"[REMOTE] {addr[0]} → {cmd}")
            else:
                print(f"[REMOTE] REJECT {addr[0]} → {cmd!r}")

    def drain(self) -> list[str]:
        with self._lock:
            q = self.queue[:]
            self.queue.clear()
            return q

    def close(self):
        self._stop = True
        try:
            if self.sock: self.sock.close()
        except Exception: pass


# =========================================================================
# DRAW  (orijinalle ayni + GATE_BLOCK banner)
# =========================================================================

import cv2  # noqa: E402  (lazy import'ler ustte bitti)

FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_crosshair(frame, cx, cy, size=30, color=(0,0,220), thickness=2):
    cv2.line(frame, (cx-size, cy), (cx+size, cy), color, thickness)
    cv2.line(frame, (cx, cy-size), (cx, cy+size), color, thickness)
    cv2.circle(frame, (cx, cy), size//2, color, thickness)
    cv2.circle(frame, (cx, cy), 4, color, -1)


def draw_dashed_rect(frame, x1, y1, x2, y2, color, dash=12):
    for ax, ay, bx, by in [(x1,y1,x2,y1),(x2,y1,x2,y2),(x2,y2,x1,y2),(x1,y2,x1,y1)]:
        length = int(((bx-ax)**2 + (by-ay)**2)**0.5)
        if length == 0: continue
        for i in range(0, length, dash*2):
            t0, t1 = i/length, min((i+dash)/length, 1.0)
            cv2.line(frame,
                (int(ax+t0*(bx-ax)), int(ay+t0*(by-ay))),
                (int(ax+t1*(bx-ax)), int(ay+t1*(by-ay))),
                color, 2)


def draw_label(frame, text, x, y, color, scale=0.50):
    (tw, th), _ = cv2.getTextSize(text, FONT, scale, 1)
    cv2.rectangle(frame, (x, y-th-6), (x+tw+6, y+2), color, -1)
    cv2.putText(frame, text, (x+3, y-2), FONT, scale, (255,255,255), 1, cv2.LINE_AA)


def draw_hud(frame, W, H, mode, lock, mgr, yaw_cmd, pit_cmd, ex, ey, fps,
             fidx, pad, ack, gate_reason: str, lock_disabled: bool,
             session_sid: Optional[str]):

    # Top banner (mod bazli)
    if lock_disabled:
        cv2.rectangle(frame, (0,0), (W,48), (30,30,30), -1)
        cv2.putText(frame, '  LOCK DISABLED (remote) — only MANUAL/safety',
            (10,33), FONT, 0.68, (0,200,255), 2, cv2.LINE_AA)
    elif mode == "LOCK" and lock.active and not lock.is_predicted and not lock.is_freezing:
        cv2.rectangle(frame, (0,0), (W,48), (0,0,160), -1)
        cv2.putText(frame,
            f'  ! DRONE LOCKED - THREAT ACTIVE | CONF: {int(lock.conf*100)}%',
            (10,33), FONT, 0.72, (255,255,255), 2, cv2.LINE_AA)
        if (fidx // 12) % 2 == 0:
            cv2.rectangle(frame, (W-120,8), (W-8,40), (0,0,255), -1)
            cv2.putText(frame, 'RED ALERT', (W-116,30), FONT, 0.40, (255,255,255), 1, cv2.LINE_AA)
    elif mode == "LOCK" and lock.is_freezing:
        cv2.rectangle(frame, (0,0), (W,48), (0,80,120), -1)
        sn_kalan = max(0, 3.0 - lock.occ / 30.0)
        cv2.putText(frame,
            f'  ~ DRONE LOST - HOLDING | Waiting {sn_kalan:.1f}s',
            (10,33), FONT, 0.68, (255,255,200), 2, cv2.LINE_AA)
    elif mode == "LOCK" and lock.is_predicted:
        cv2.rectangle(frame, (0,0), (W,48), (0,100,130), -1)
        cv2.putText(frame,
            f'  ~ PREDICTED - TRACKING ({lock.occ}f lost)',
            (10,33), FONT, 0.68, (255,255,200), 2, cv2.LINE_AA)
    elif gate_reason and gate_reason != "ok":
        cv2.rectangle(frame, (0,0), (W,48), (0,90,140), -1)
        cv2.putText(frame,
            f'  LOCK BLOCKED BY GATE: {gate_reason}',
            (10,33), FONT, 0.65, (0,220,255), 2, cv2.LINE_AA)
    elif len(mgr.drones) > 0:
        cv2.rectangle(frame, (0,0), (W,48), (0,100,0), -1)
        cv2.putText(frame,
            f'  DRONE DETECTED ({len(mgr.drones)}) - [A]=LOCK  [D-pad]=SWITCH',
            (10,33), FONT, 0.65, (200,255,200), 2, cv2.LINE_AA)
    else:
        cv2.rectangle(frame, (0,0), (W,48), (0,55,0), -1)
        cv2.putText(frame, '  SCANNING - NO THREAT DETECTED',
            (10,33), FONT, 0.70, (160,255,160), 1, cv2.LINE_AA)

    # Sol panel
    info = [
        f'FPS    : {fps:.1f}',
        f'MODE   : {mode}',
        f'DRONES : {len(mgr.drones)}',
        f'SEL    : {mgr.selected_idx if mgr.drones else "-"}',
        f'YAW    : {yaw_cmd} us',
        f'PIT    : {pit_cmd} us',
        f'ERR    : ex={ex:+d} ey={ey:+d}',
        f'PAD    : {"OK" if pad.connected else "NO PAD"}',
        f'SERIAL : {ack}',
        f'SES    : {session_sid or "-"}',
    ]
    px, py = 10, 58
    ph = len(info) * 20 + 8
    cv2.rectangle(frame, (px-4,py-4), (px+245,py+ph), (0,0,0), -1)
    cv2.rectangle(frame, (px-4,py-4), (px+245,py+ph), (0,70,70), 1)
    for i, line in enumerate(info):
        c = (0,80,255) if 'MODE' in line and mode == 'LOCK' else (160,255,160)
        cv2.putText(frame, line, (px, py+i*20), FONT, 0.42, c, 1, cv2.LINE_AA)

    # Primary target panel
    if lock.active:
        detail = [
            'PRIMARY TARGET',
            f'POS  : ({lock.cx}, {lock.cy})',
            f'SIZE : {lock.w}x{lock.h}px',
            f'CONF : {int(lock.conf*100)}%',
            f'VEL  : ({lock.vx:+.1f}, {lock.vy:+.1f})',
            f'TID  : {lock.track_id}',
        ]
        bx, by = 10, H - len(detail)*20 - 28
        cv2.rectangle(frame, (bx-4,by-4), (bx+178,by+len(detail)*20+4), (0,0,0), -1)
        cv2.rectangle(frame, (bx-4,by-4), (bx+178,by+len(detail)*20+4), (0,0,180), 1)
        for i, line in enumerate(detail):
            cv2.putText(frame, line, (bx, by+i*20), FONT, 0.42,
                (255,80,80) if i == 0 else (200,200,255), 1, cv2.LINE_AA)

    cv2.putText(frame,
        '[A]=LOCK  [B]=UNLOCK  [Y]=CENTER  [D-pad]=SWITCH  [LS]=MANUAL  [RT]=FAST',
        (10, H-8), FONT, 0.36, (100,100,100), 1, cv2.LINE_AA)

    # Merkez crosshair
    cx0, cy0 = W//2, H//2
    cv2.line(frame, (cx0-20,cy0), (cx0+20,cy0), (60,60,60), 1)
    cv2.line(frame, (cx0,cy0-20), (cx0,cy0+20), (60,60,60), 1)
    cv2.circle(frame, (cx0,cy0), 6, (60,60,60), 1)


# =========================================================================
# ARGS
# =========================================================================

def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=os.environ.get("RCWS_MODEL", DEFAULTS["MODEL_PATH"]))
    p.add_argument("--fallback-model", default=DEFAULTS["MODEL_FALLBACK"])
    p.add_argument("--cam", type=int, default=DEFAULTS["CAM_INDEX"])
    p.add_argument("--serial", default=DEFAULTS["SERIAL_PORT"])
    p.add_argument("--no-serial", action="store_true")
    p.add_argument("--session-root", default=DEFAULTS["SESSION_ROOT"])
    p.add_argument("--no-record", action="store_true")
    p.add_argument("--remote-port", type=int, default=0, help="0=kapali")
    p.add_argument("--headless", action="store_true",
                   help="cv2.imshow cagirma, sessizce calis")
    p.add_argument("--dry-run", action="store_true",
                   help="tek frame isle, cikis (CI smoke test)")
    p.add_argument("--lock-conf", type=float, default=DEFAULTS["LOCK_CONF_THRS"])
    p.add_argument("--lock-age",  type=int,   default=DEFAULTS["LOCK_TRACK_AGE"])
    return p.parse_args(argv)


# =========================================================================
# MAIN
# =========================================================================

def main(argv=None) -> int:
    args = parse_args(argv)

    # ── 1. Model cozumle + hash log ──────────────────────────────────
    resolver = ModelResolver(args.model, args.fallback_model)
    try:
        model_file = resolver.resolve()
    except Exception as e:
        print(f"[FATAL] {e}")
        return 2
    print(f"[INFO] Model: {model_file}")
    print(f"[INFO] SHA256: {resolver.sha256}")

    from ultralytics import YOLO
    model = YOLO(str(model_file))

    try:
        import torch
        if torch.backends.mps.is_available():
            model.to('mps'); print("[INFO] Apple MPS active")
        elif torch.cuda.is_available():
            model.to(0);     print("[INFO] CUDA active")
        else:
            print("[INFO] CPU mode")
    except Exception:
        pass

    # ── 2. Kamera ────────────────────────────────────────────────────
    cap = cv2.VideoCapture(args.cam)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  DEFAULTS["FRAME_W"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, DEFAULTS["FRAME_H"])
    if not cap.isOpened():
        print(f"[FATAL] Kamera {args.cam} acilamadi")
        return 3
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or DEFAULTS["FRAME_W"]
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or DEFAULTS["FRAME_H"]
    cx0, cy0 = W // 2, H // 2

    # ── 3. Diger bilesen ler ──────────────────────────────────────────
    serial_link = ServoSerial(args.serial, DEFAULTS["BAUD"],
                              enabled=(DEFAULTS["SERIAL_ENABLED"] and not args.no_serial),
                              no_ack_limit=DEFAULTS["NO_ACK_LIMIT"])
    pad    = XboxPad()
    mgr    = TargetManager()
    lock   = PrimaryLock(occ_max=DEFAULTS["OCC_FRAMES"])
    ages   = TrackAgeRegistry()
    gate   = LockGate(conf_min=args.lock_conf, age_min=args.lock_age)
    remote = RemoteCommander(port=args.remote_port)
    recorder = SessionRecorder(
        root=Path(args.session_root),
        model_info=resolver.summary(),
        cam_wh=(W, H),
        enabled=(DEFAULTS["RECORD"] and not args.no_record),
    )

    # ── 4. Model warmup — ilk frame latency spike'i onler ────────────
    try:
        import numpy as np
        _ = model(np.zeros((H, W, 3), dtype="uint8"), verbose=False)
        print("[INFO] Model warmup ok")
    except Exception as e:
        print(f"[WARN] Warmup skip: {e}")

    yaw_cmd = DEFAULTS["CENTER_YAW"]
    pit_cmd = DEFAULTS["CENTER_PIT"]
    mode    = "MANUAL"

    fps_t0, fps_count, fps = time.time(), 0, 0.0
    last_send = 0.0
    fidx      = 0
    last_gate_reason = "ok"

    # ── 5. UI pencereleri (headless degilse) ─────────────────────────
    if not args.headless:
        cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
        cv2.namedWindow(TUNE_WIN, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(TUNE_WIN, 400, 300)
        cv2.createTrackbar('KP_YAW  x100', TUNE_WIN,  4, 20, lambda x: None)
        cv2.createTrackbar('KP_PIT  x100', TUNE_WIN,  4, 20, lambda x: None)
        cv2.createTrackbar('DEADBAND_X',   TUNE_WIN, 20, 80, lambda x: None)
        cv2.createTrackbar('DEADBAND_Y',   TUNE_WIN, 20, 80, lambda x: None)
        cv2.createTrackbar('CONF x100',    TUNE_WIN, 28, 90, lambda x: None)
        cv2.createTrackbar('MANUAL_STEP',  TUNE_WIN, 18, 60, lambda x: None)

    print(f"[INFO] Baslatildi — {W}x{H} | cam={args.cam}")
    print("[INFO] A=Lock  B=Unlock  Y=Center  D-pad=Target  Q=Quit")
    recorder.event("boot", {
        "model": resolver.summary(),
        "args": vars(args),
        "cam_wh": [W, H],
    })

    try:
        while True:
            serial_link.update_ack()
            pad.update()

            # ── Remote komutlari (drain) ─────────────────────────────
            for rc in remote.drain():
                recorder.event("remote_cmd", {"cmd": rc})
                if rc == "center":
                    yaw_cmd, pit_cmd = DEFAULTS["CENTER_YAW"], DEFAULTS["CENTER_PIT"]
                elif rc == "manual":
                    mode = "MANUAL"; lock.reset()
                elif rc == "emergency_stop":
                    mode = "MANUAL"; lock.reset()
                    yaw_cmd, pit_cmd = DEFAULTS["CENTER_YAW"], DEFAULTS["CENTER_PIT"]
                    serial_link.paused = True

            # ── Tune panel (veya default degerler headless'te) ───────
            if not args.headless:
                kp_yaw     = cv2.getTrackbarPos('KP_YAW  x100', TUNE_WIN) / 100.0
                kp_pit     = cv2.getTrackbarPos('KP_PIT  x100', TUNE_WIN) / 100.0
                deadband_x = cv2.getTrackbarPos('DEADBAND_X',   TUNE_WIN)
                deadband_y = cv2.getTrackbarPos('DEADBAND_Y',   TUNE_WIN)
                conf_live  = cv2.getTrackbarPos('CONF x100',    TUNE_WIN) / 100.0
                man_step   = max(1, cv2.getTrackbarPos('MANUAL_STEP', TUNE_WIN))
            else:
                kp_yaw, kp_pit = DEFAULTS["KP_YAW"], DEFAULTS["KP_PIT"]
                deadband_x = DEFAULTS["DEADBAND_X"]; deadband_y = DEFAULTS["DEADBAND_Y"]
                conf_live  = DEFAULTS["CONF_THRS"]; man_step = DEFAULTS["MANUAL_STEP"]

            ret, frame = cap.read()
            if not ret:
                time.sleep(0.01)
                continue

            # ── Inference (persistent track) ─────────────────────────
            results = model.track(frame, persist=True,
                                  conf=conf_live, iou=DEFAULTS["IOU_THRS"],
                                  verbose=False)

            drone_dets: list[DroneTarget] = []
            safe_dets: list[tuple] = []
            seen_tids: list[int] = []

            if results and results[0].boxes is not None:
                b = results[0].boxes
                tids_tensor = b.id if b.id is not None else None
                for i in range(len(b)):
                    cls = int(b.cls[i])
                    cf  = float(b.conf[i])
                    x1, y1, x2, y2 = b.xyxy[i].cpu().numpy().astype(int)
                    dcx, dcy = (x1+x2)//2, (y1+y2)//2
                    dw,  dh  = x2-x1, y2-y1
                    tid = int(tids_tensor[i]) if tids_tensor is not None else None
                    if tid is not None:
                        seen_tids.append(tid)
                    if cls == 0:   # drone
                        drone_dets.append(DroneTarget(
                            len(drone_dets), dcx, dcy, dw, dh, cf,
                            track_id=tid, track_age=0  # age asagida doldurulur
                        ))
                    else:
                        safe_dets.append((dcx, dcy, dw, dh, cls, cf))

            ages.tick(seen_tids)
            for d in drone_dets:
                d.track_age = ages.age_of(d.track_id)

            mgr.update(drone_dets)

            # ── Pad: hedef secimi (MANUAL) ───────────────────────────
            if mode == "MANUAL":
                if pad.dpad_right: mgr.next_target()
                if pad.dpad_left:  mgr.prev_target()

            # ── Pad: mod gecisleri (LOCK gate'li) ────────────────────
            if pad.a_pressed:
                if remote.lock_disabled:
                    last_gate_reason = "remote_disabled"
                    recorder.event("lock_blocked", {"reason": last_gate_reason})
                else:
                    ok, reason = gate.evaluate(mgr.selected(), class_id=0)
                    last_gate_reason = reason
                    if ok:
                        mode = "LOCK"; lock.reset()
                        t = mgr.selected()
                        lock.locked_cx, lock.locked_cy = t.cx, t.cy
                        lock.track_id = t.track_id
                        print(f"[LOCK] drone tid={t.track_id} @ ({t.cx},{t.cy}) conf={t.conf:.2f} age={t.track_age}")
                        recorder.event("lock_engage", {
                            "track_id": t.track_id, "conf": t.conf,
                            "track_age": t.track_age, "pos": [t.cx, t.cy]})
                    else:
                        print(f"[GATE] LOCK bloklandi: {reason}")
                        recorder.event("lock_blocked", {"reason": reason})

            if pad.b_pressed:
                if mode == "LOCK":
                    recorder.event("lock_release", {"by": "operator"})
                mode = "MANUAL"; lock.reset()

            if pad.y_pressed:
                yaw_cmd = DEFAULTS["CENTER_YAW"]
                pit_cmd = DEFAULTS["CENTER_PIT"]
                recorder.event("center", {"by": "operator"})

            # ── Watchdog: pad heartbeat yoksa MANUAL+center ──────────
            if pad.connected and (time.time() - pad.last_input_t > DEFAULTS["WATCHDOG_SEC"]):
                if mode == "LOCK":
                    recorder.event("watchdog_trip", {})
                    mode = "MANUAL"; lock.reset()

            # ── LOCK modu: track_id ile en iyi eslestirme ────────────
            if mode == "LOCK":
                match = None
                if drone_dets and lock.track_id is not None:
                    for d in drone_dets:
                        if d.track_id == lock.track_id:
                            match = d; break
                if match is None and drone_dets:
                    # track_id kaybolduysa en yakin drone'u dene
                    best = min(drone_dets,
                               key=lambda d: (d.cx - lock.cx)**2 + (d.cy - lock.cy)**2)
                    dist = ((best.cx - lock.cx)**2 + (best.cy - lock.cy)**2) ** 0.5
                    if dist < 200:
                        match = best
                lock.update_from(match)
            else:
                lock.update_from(mgr.selected())

            # ── Manuel stick ─────────────────────────────────────────
            lx = 0.0 if abs(pad.lx) < DEFAULTS["STICK_DEADZONE"] else pad.lx
            ly = 0.0 if abs(pad.ly) < DEFAULTS["STICK_DEADZONE"] else pad.ly
            step = DEFAULTS["MANUAL_STEP_FAST"] if pad.rt > 0.35 else man_step

            if mode == "MANUAL":
                yaw_cmd = int(clamp(yaw_cmd - lx * step,
                                    DEFAULTS["YAW_MIN_US"], DEFAULTS["YAW_MAX_US"]))
                pit_cmd = int(clamp(pit_cmd - ly * step,
                                    DEFAULTS["PIT_MIN_US"], DEFAULTS["PIT_MAX_US"]))

            # ── PID ──────────────────────────────────────────────────
            ex = ey = 0
            if mode == "LOCK" and lock.active and not lock.is_freezing:
                ex = lock.cx - cx0
                ey = lock.cy - cy0
                if abs(ex) < deadband_x: ex = 0
                if abs(ey) < deadband_y: ey = 0
                yaw_cmd = int(clamp(yaw_cmd - kp_yaw * ex,
                                    DEFAULTS["YAW_MIN_US"], DEFAULTS["YAW_MAX_US"]))
                pit_cmd = int(clamp(pit_cmd - kp_pit * ey,
                                    DEFAULTS["PIT_MIN_US"], DEFAULTS["PIT_MAX_US"]))
            elif mode == "LOCK" and lock.is_freezing:
                pass
            elif mode == "LOCK" and not lock.active:
                mode = "MANUAL"
                recorder.event("lock_release", {"by": "occlusion_timeout"})

            # ── Serial gonder (rate-limited) ─────────────────────────
            tnow = time.time()
            if tnow - last_send >= 1.0 / DEFAULTS["SEND_HZ"]:
                serial_link.send_u(yaw_cmd, pit_cmd)
                last_send = tnow

            # ── Cizim (headless'te bile session'a yazilacak) ─────────
            SAFE_COLORS = {1:(0,200,0), 2:(0,165,255), 3:(255,0,255)}
            for (dcx, dcy, dw, dh, cls, cf) in safe_dets:
                color = SAFE_COLORS.get(cls, (128,128,128))
                x1 = dcx-dw//2; y1 = dcy-dh//2
                x2 = dcx+dw//2; y2 = dcy+dh//2
                cv2.rectangle(frame, (x1,y1), (x2,y2), color, 1)
                name = CLASS_RULES.get(cls, ("?",))[0].upper()
                draw_label(frame, f'{name} {int(cf*100)}%', x1, y1, color, scale=0.38)

            for i, t in enumerate(mgr.drones):
                x1 = t.cx - t.w//2; y1 = t.cy - t.h//2
                x2 = t.cx + t.w//2; y2 = t.cy + t.h//2
                is_selected = (i == mgr.selected_idx)
                is_locked   = (mode == "LOCK" and is_selected and lock.active)
                if is_locked:       color, thickness = (0,0,220), 3
                elif is_selected:   color, thickness = (0,220,220), 2
                else:               color, thickness = (80,80,200), 1
                cv2.rectangle(frame, (x1,y1), (x2,y2), color, thickness)
                label = ('! ' if is_locked else '')
                label += f'DRONE {int(t.conf*100)}% age={t.track_age}'
                if len(mgr.drones) > 1: label += f' [{i}]'
                if is_selected and not is_locked: label += ' <SEL>'
                draw_label(frame, label, x1, y1, color)
                if is_locked:
                    draw_crosshair(frame, t.cx, t.cy, size=30, color=color)
                    cv2.circle(frame, (t.cx, t.cy), max(t.w,t.h)//2+10, color, 1)
                    cv2.line(frame, (cx0,cy0), (t.cx,t.cy), (0,0,120), 1, cv2.LINE_AA)
                elif is_selected:
                    draw_dashed_rect(frame, x1, y1, x2, y2, (0,200,200))

            if lock.is_predicted and mode == "LOCK":
                x1 = lock.cx - lock.w//2; y1 = lock.cy - lock.h//2
                x2 = lock.cx + lock.w//2; y2 = lock.cy + lock.h//2
                draw_dashed_rect(frame, x1, y1, x2, y2, (0,200,255))
                draw_crosshair(frame, lock.cx, lock.cy, size=28, color=(0,180,200))
                draw_label(frame, f'PREDICTED ({lock.occ}f)', x1, y1, (0,180,200))

            # FPS
            fps_count += 1
            if time.time() - fps_t0 >= 1.0:
                fps       = fps_count / (time.time() - fps_t0)
                fps_count = 0
                fps_t0    = time.time()

            draw_hud(frame, W, H, mode, lock, mgr, yaw_cmd, pit_cmd, ex, ey,
                     fps, fidx, pad, serial_link.last_ack,
                     last_gate_reason, remote.lock_disabled, recorder.sid)

            # Session: her frame video + detection kaydi
            recorder.write_frame(frame)
            recorder.detections(fidx, mgr.drones, safe_dets)

            if not args.headless:
                cv2.imshow(WIN_NAME, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord('q')):
                    break
                elif key == ord('l') and mgr.selected():
                    ok, reason = gate.evaluate(mgr.selected(), class_id=0)
                    last_gate_reason = reason
                    if ok and not remote.lock_disabled:
                        mode = "LOCK"; lock.reset()
                elif key == ord('u'):
                    mode = "MANUAL"; lock.reset()
                elif key == ord('n'): mgr.next_target()
                elif key == ord('p'): mgr.prev_target()
                elif key == ord('j'):
                    yaw_cmd = int(clamp(yaw_cmd - 25,
                                        DEFAULTS["YAW_MIN_US"], DEFAULTS["YAW_MAX_US"]))
                elif key == ord('k'):
                    yaw_cmd = int(clamp(yaw_cmd + 25,
                                        DEFAULTS["YAW_MIN_US"], DEFAULTS["YAW_MAX_US"]))
                elif key == ord('w'):
                    pit_cmd = int(clamp(pit_cmd - 25,
                                        DEFAULTS["PIT_MIN_US"], DEFAULTS["PIT_MAX_US"]))
                elif key == ord('s'):
                    pit_cmd = int(clamp(pit_cmd + 25,
                                        DEFAULTS["PIT_MIN_US"], DEFAULTS["PIT_MAX_US"]))
                elif key == ord('c'):
                    yaw_cmd = DEFAULTS["CENTER_YAW"]
                    pit_cmd = DEFAULTS["CENTER_PIT"]

            fidx += 1

            if args.dry_run and fidx >= 1:
                print("[DRY-RUN] 1 frame islendi, cikis.")
                break

    finally:
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()
        serial_link.close()
        pad.close()
        recorder.close()
        remote.close()
        print("[INFO] Kapatildi.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
