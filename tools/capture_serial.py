"""Save a read-only ESP32-S3 UART transcript. Requires pyserial."""

import argparse
from pathlib import Path
import time

import serial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port")
    parser.add_argument("log", type=Path)
    parser.add_argument("--seconds", type=int, default=3600)
    args = parser.parse_args()

    with serial.Serial(port=None, baudrate=115200, timeout=0.25) as conn:
        conn.port = args.port
        conn.dtr = conn.rts = False
        conn.open()
        deadline = time.monotonic() + args.seconds
        completed = healthy = False
        with args.log.open("xb") as log:
            pending = bytearray()
            while time.monotonic() < deadline:
                chunk = conn.read(conn.in_waiting or 1)
                if not chunk:
                    continue
                log.write(chunk)
                log.flush()
                pending.extend(chunk)
                while (end := pending.find(b"\n")) >= 0:
                    line = bytes(pending[:end])
                    del pending[:end+1]
                    print(line.decode("utf-8", errors="replace").rstrip("\r"), flush=True)
                    if b"WEIGHT_REQUEST " in line or b"WEIGHT_RESUME " in line:
                        raise SystemExit("Board requested an upload. Verify dseek.bin on the SD card.")
                    completed |= b"DEEPSEEK_DONE mode=full " in line
                    healthy |= b"DEEPSEEK_STATUS ESP_OK" in line
                    if b"TEST_DONE" in line:
                        if not (completed and healthy):
                            raise SystemExit("Board finished with an error. See the captured log.")
                        return
    raise SystemExit("Timed out waiting for the board. The captured log is saved.")


if __name__ == "__main__":
    main()
