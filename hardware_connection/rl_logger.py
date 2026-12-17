#!/usr/bin/env python3
"""100 Hz Bluetooth SPP / USB Serial logger for ESP32 RL balancing runs (Phase 2A scaffold)."""

from __future__ import annotations

import argparse
from pathlib import Path

ESP32_MAC = "6C:C8:40:06:41:52"
PORT = 1
CONNECT_TIMEOUT_S = 10.0
RL_LOG_DIR = Path(__file__).resolve().parent / "rl_logs"

CSV_HEADER = (
    "t_ms,dt_us,raw_ax,raw_ay,raw_az,raw_gx,raw_gy,raw_gz,"
    "pitch_deg,gyro_pitch_dps,gyro_yaw_dps,rl_action,"
    "eff_L,eff_R,signed_pwm_L,signed_pwm_R,"
    "enc_delta_L,enc_delta_R,speed_L,speed_R,armed,tripped"
)

CSV_COLUMNS = CSV_HEADER.split(",")


class RLLogger:
    """Client scaffold for ESP32 Bluetooth SPP / Serial 100 Hz RL telemetry capture."""

    def __init__(
        self,
        mac: str = ESP32_MAC,
        port: int = PORT,
        serial_port: str | None = None,
        log_dir: Path | str = RL_LOG_DIR,
    ) -> None:
        self.mac = mac
        self.port = int(port)
        self.serial_port = serial_port
        self.log_dir = Path(log_dir)
        self.sock = None

    def connect(self) -> None:
        raise NotImplementedError("Bluetooth/Serial connection handling is implemented in Phase 3A.")

    def send_cmd(self, cmd: str) -> str:
        raise NotImplementedError(f"Command '{cmd}' transport is implemented in Phase 3A.")

    def close(self) -> None:
        if self.sock is not None:
            try:
                self.sock.close()
            finally:
                self.sock = None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mac", default=ESP32_MAC, help="ESP32 Classic Bluetooth MAC address")
    parser.add_argument("--port", type=int, default=PORT, help="RFCOMM channel number")
    parser.add_argument("--serial", default=None, help="Optional USB serial device fallback")
    parser.add_argument("--log-dir", type=Path, default=RL_LOG_DIR, help="Output directory for CSV/JSON logs")
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    logger = RLLogger(mac=args.mac, port=args.port, serial_port=args.serial, log_dir=args.log_dir)
    print(f"RLLogger scaffold ready (target MAC={logger.mac}, log_dir={logger.log_dir})")
    print(f"100 Hz columns ({len(CSV_COLUMNS)}): {CSV_HEADER}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
