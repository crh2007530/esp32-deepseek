import json
import queue
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from tokenizer import QwenTokenizer

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
V4_LOG = PROJECT_DIR / "run_v4_baremetal_batch16.log"
VOCAB_JSON = BASE_DIR / "qwen_vocab.json"
PORT = 18765

print("[INIT] Loading DeepSeek-R1-Distill-Qwen-1.5B BPE tokenizer (151,936 vocab)...", flush=True)
tokenizer = QwenTokenizer(VOCAB_JSON)
print(f"[INIT] Tokenizer ready ({len(tokenizer.tokens)} tokens, {len(tokenizer.bpe_ranks)} merges).", flush=True)

clients = []
clients_lock = threading.Lock()
worker_stop = threading.Event()
worker_thread = None

ser_lock = threading.Lock()
live_ser = None
live_connected_event = threading.Event()

msg_seq = 0

state = {
    "mode": "idle",
    "com_port": "COM3",
    "com_connected": False,
    "freq_mhz": 0.0,
    "mbps": 0.0,
    "layer": -1,
    "total_layers": 28,
    "batch_k": 16,
    "read_bytes": 0,
    "layer_ms": 0.0,
    "layers_history": [],
    "tokens": [],
    "crc_err": 0,
    "timeouts": 0,
    "recoveries": 0,
    "elapsed_s": 0.0,
    "total_s": 0.0,
    "per_token_s": 0.0,
    "math_s": 0.0,
    "overlap_s": 0.0,
    "status": "READY",
    "free_psram": 0,
    "free_int": 0,
    "recent_lines": [],
    "chat": {
        "ready": False,
        "busy": False,
        "phase": "DISCONNECTED",
        "max_prompt": 32,
        "max_ctx": 48,
        "messages": [],
    },
}


def next_msg_id():
    global msg_seq
    msg_seq += 1
    return msg_seq


def broadcast(event_type, payload):
    msg = f"event: {event_type}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
    with clients_lock:
        dead = []
        for q in clients:
            try:
                q.put_nowait(msg)
            except Exception:
                dead.append(q)
        for q in dead:
            clients.remove(q)


def reset_pass_progress():
    state["layer"] = -1
    state["read_bytes"] = 0
    state["layer_ms"] = 0.0
    state["layers_history"] = []
    state["elapsed_s"] = 0.0


def reset_state(mode_name, keep_chat=True):
    chat_keep = state["chat"] if keep_chat else {
        "ready": False,
        "busy": False,
        "phase": "IDLE",
        "max_prompt": 32,
        "max_ctx": 48,
        "messages": [],
    }
    state.update({
        "mode": mode_name,
        "freq_mhz": state["freq_mhz"] if keep_chat and mode_name.startswith("LIVE") else 0.0,
        "mbps": 0.0,
        "layer": -1,
        "total_layers": 28,
        "batch_k": 16,
        "read_bytes": 0,
        "layer_ms": 0.0,
        "layers_history": [],
        "tokens": [],
        "crc_err": 0,
        "timeouts": 0,
        "recoveries": 0,
        "elapsed_s": 0.0,
        "total_s": 0.0,
        "per_token_s": 0.0,
        "math_s": 0.0,
        "overlap_s": 0.0,
        "status": "RUNNING",
        "recent_lines": [],
        "chat": chat_keep,
    })
    broadcast("state", state)


def _active_assistant_msg():
    msgs = state["chat"]["messages"]
    for m in reversed(msgs):
        if m["role"] == "assistant" and m.get("status") in ("prefill", "generating"):
            return m
    return None


def send_serial_cmd(cmd_str: str):
    with ser_lock:
        if live_ser is None or not live_ser.is_open:
            return False, "COM3 未连接，请先点击「连接 COM3」"
        try:
            payload = (cmd_str.strip() + "\n").encode("ascii", errors="ignore")
            live_ser.write(payload)
            live_ser.flush()
            return True, "OK"
        except Exception as e:
            return False, str(e)


RE_SD_READY = re.compile(r"FAST_SD_READY(?:_V4)?\s+freq_hz=(\d+).*?preflight_MBps=([0-9.]+)")
RE_SETUP = re.compile(r"DEEPSEEK_SETUP.*?free_psram=(\d+)\s+free_int=(\d+)")
RE_BATCH = re.compile(r"BENCH_V[34]_BATCH(\d+)_START\s+K=(\d+)")
RE_LAYER = re.compile(r"DEEPSEEK_LAYER\s+pos=(\d+)\s+layer=(\d+)\s+first=([^ ]+)\s+sample17=([^ ]+)\s+sample777=([^ ]+)\s+last=([^ ]+)\s+read_bytes=(\d+)\s+elapsed_ms=([0-9.]+)")
RE_TOKEN = re.compile(r"DEEPSEEK_TOKEN\s+mode=full\s+pos=(\d+)\s+id=(\d+)\s+score=([^ ]+)\s+elapsed_ms=([0-9.]+)")
RE_DONE = re.compile(r"BENCH_V[34]_BATCH\d+_DONE\s+K=(\d+)\s+total_s=([0-9.]+)\s+per_token_s=([0-9.]+)\s+sd_MBps=([0-9.]+)\s+freq_hz=(\d+)\s+math_s=([0-9.]+)\s+overlap_saved_s=([0-9.]+)\s+crc_err=(\d+)\s+to=(\d+)\s+rec=(\d+)")

RE_CHAT_READY = re.compile(r"CHAT_READY\s+max_prompt=(\d+)\s+max_ctx=(\d+)\s+freq_hz=(\d+)")
RE_PONG = re.compile(r"PONG\s+busy=(\d+)\s+freq_hz=(\d+)\s+layer=(-?\d+)\s+phase=(\S+)")
RE_CHAT_START = re.compile(r"CHAT_START\s+prompt_len=(\d+)\s+max_gen=(\d+)")
RE_CHAT_PREFILL_DONE = re.compile(r"CHAT_PREFILL_DONE\s+prompt_len=(\d+)\s+elapsed_s=([0-9.]+)\s+sd_MBps=([0-9.]+)\s+freq_hz=(\d+)\s+crc_err=(\d+)\s+to=(\d+)")
RE_CHAT_STEP_START = re.compile(r"CHAT_STEP_START\s+step=(\d+)\s+pos=(\d+)\s+in_tok=(\d+)")
RE_CHAT_TOK = re.compile(r"CHAT_TOK\s+step=(\d+)\s+pos=(\d+)\s+id=(\d+)\s+score=([^ ]+)\s+elapsed_s=([0-9.]+)\s+sd_MBps=([0-9.]+)")
RE_CHAT_DONE = re.compile(r"CHAT_DONE\s+steps=(\d+)\s+total_s=([0-9.]+)\s+aborted=(\d+)\s+crc_err=(\d+)\s+to=(\d+)")


def ingest_line(raw_line, start_ts):
    line = raw_line.strip()
    if not line:
        return
    state["recent_lines"] = (state["recent_lines"] + [line])[-24:]
    changed = False

    m = RE_SD_READY.search(line)
    if m:
        state["freq_mhz"] = int(m.group(1)) / 1e6
        state["mbps"] = float(m.group(2))
        state["status"] = "SD_LOCKED"
        changed = True

    m = RE_SETUP.search(line)
    if m:
        state["free_psram"] = int(m.group(1))
        state["free_int"] = int(m.group(2))
        changed = True

    m = RE_CHAT_READY.search(line)
    if m:
        state["chat"]["max_prompt"] = int(m.group(1))
        state["chat"]["max_ctx"] = int(m.group(2))
        state["freq_mhz"] = int(m.group(3)) / 1e6
        state["chat"]["ready"] = True
        state["chat"]["busy"] = False
        state["chat"]["phase"] = "IDLE"
        state["status"] = "CHAT_READY"
        changed = True

    m = RE_PONG.search(line)
    if m:
        busy = int(m.group(1))
        state["freq_mhz"] = int(m.group(2)) / 1e6
        lyr = int(m.group(3))
        phase = m.group(4)
        state["chat"]["busy"] = bool(busy)
        state["chat"]["ready"] = not bool(busy)
        state["chat"]["phase"] = phase
        if lyr >= 0:
            state["layer"] = lyr
        state["status"] = "CHAT_READY" if not busy else f"BUSY_{phase}"
        changed = True

    m = RE_BATCH.search(line)
    if m:
        reset_pass_progress()
        state["batch_k"] = int(m.group(2))
        state["chat"]["busy"] = True
        state["chat"]["ready"] = False
        state["chat"]["phase"] = "BENCH"
        state["status"] = f"INFER_K{state['batch_k']}"
        changed = True

    m = RE_CHAT_START.search(line)
    if m:
        plen = int(m.group(1))
        mgen = int(m.group(2))
        reset_pass_progress()
        state["batch_k"] = min(16, plen)
        state["chat"]["busy"] = True
        state["chat"]["ready"] = False
        state["chat"]["phase"] = "PREFILL"
        state["status"] = f"CHAT_PREFILL_K{state['batch_k']}"
        amsg = _active_assistant_msg()
        if amsg is None:
            amsg = {
                "id": next_msg_id(),
                "role": "assistant",
                "text": "",
                "token_ids": [],
                "tokens_detail": [],
                "status": "prefill",
                "max_gen": mgen,
                "cur_step": 0,
                "total_s": 0.0,
            }
            state["chat"]["messages"].append(amsg)
        else:
            amsg["status"] = "prefill"
            amsg["max_gen"] = mgen
        changed = True

    m = RE_CHAT_STEP_START.search(line)
    if m:
        step = int(m.group(1))
        reset_pass_progress()
        state["batch_k"] = 1
        state["chat"]["phase"] = "GEN"
        state["status"] = f"CHAT_GEN_#{step + 1}"
        amsg = _active_assistant_msg()
        if amsg:
            amsg["status"] = "generating"
            amsg["cur_step"] = step
        changed = True

    m = RE_LAYER.search(line)
    if m:
        layer = int(m.group(2))
        if layer != state["layer"]:
            rbytes = int(m.group(7))
            lms = float(m.group(8))
            state["layer"] = layer
            state["read_bytes"] = rbytes
            state["layer_ms"] = lms
            state["layers_history"] = [x for x in state["layers_history"] if x["layer"] != layer]
            state["layers_history"].append({"layer": layer, "ms": lms})
            state["elapsed_s"] = round(sum(x["ms"] for x in state["layers_history"]) / 1000.0, 2)
            if lms > 0:
                state["mbps"] = round(26.32448 / (lms / 1000.0), 3)
            changed = True

    m = RE_CHAT_PREFILL_DONE.search(line)
    if m:
        state["elapsed_s"] = float(m.group(2))
        state["mbps"] = float(m.group(3))
        state["freq_mhz"] = int(m.group(4)) / 1e6
        state["crc_err"] = int(m.group(5))
        state["timeouts"] = int(m.group(6))
        state["layer"] = 28
        state["read_bytes"] = 929200128
        changed = True

    m = RE_CHAT_TOK.search(line)
    if m:
        step = int(m.group(1))
        pos = int(m.group(2))
        tid = int(m.group(3))
        sc = float(m.group(4))
        es = float(m.group(5))
        mbps = float(m.group(6))
        state["mbps"] = mbps
        state["layer"] = 28
        state["read_bytes"] = 929200128
        tok_txt = tokenizer.decode_token_label(tid)

        amsg = _active_assistant_msg()
        if amsg is not None:
            amsg["token_ids"].append(tid)
            amsg["tokens_detail"].append({
                "step": step,
                "pos": pos,
                "id": tid,
                "label": tok_txt,
                "score": round(sc, 2),
                "elapsed_s": round(es, 2),
                "mbps": round(mbps, 3),
            })
            amsg["text"] = tokenizer.decode_ids(amsg["token_ids"], skip_special=False)
            amsg["cur_step"] = step + 1
            amsg["status"] = "generating"

        tok_entry = {"pos": pos, "id": tid, "label": tok_txt, "score": sc, "per_tok_s": round(es, 2)}
        state["tokens"] = (state["tokens"] + [tok_entry])[-12:]
        changed = True

    m = RE_CHAT_DONE.search(line)
    if m:
        steps = int(m.group(1))
        tot_s = float(m.group(2))
        aborted = int(m.group(3))
        state["crc_err"] = int(m.group(4))
        state["timeouts"] = int(m.group(5))
        state["total_s"] = tot_s
        state["chat"]["busy"] = False
        state["chat"]["phase"] = "IDLE"
        state["status"] = "CHAT_ABORTED" if aborted else "CHAT_DONE"
        amsg = _active_assistant_msg()
        if amsg is not None:
            amsg["status"] = "aborted" if aborted else "done"
            amsg["total_s"] = round(tot_s, 2)
        changed = True

    m = RE_TOKEN.search(line)
    if m:
        pos = int(m.group(1))
        tid = int(m.group(2))
        sc = float(m.group(3))
        ems = float(m.group(4))
        tok_txt = tokenizer.decode_token_label(tid)
        tok_entry = {"pos": pos, "id": tid, "label": tok_txt, "score": sc, "per_tok_s": round(ems / 1000.0, 2)}
        state["tokens"] = [t for t in state["tokens"] if t["pos"] != pos] + [tok_entry]
        state["tokens"].sort(key=lambda t: t["pos"])
        changed = True

    m = RE_DONE.search(line)
    if m:
        state["batch_k"] = int(m.group(1))
        state["total_s"] = float(m.group(2))
        state["per_token_s"] = float(m.group(3))
        state["mbps"] = float(m.group(4))
        state["freq_mhz"] = int(m.group(5)) / 1e6
        state["math_s"] = float(m.group(6))
        state["overlap_s"] = float(m.group(7))
        state["crc_err"] = int(m.group(8))
        state["timeouts"] = int(m.group(9))
        state["recoveries"] = int(m.group(10))
        state["elapsed_s"] = state["total_s"]
        state["layer"] = 28
        state["read_bytes"] = 929200128
        state["status"] = "ESP_OK_DONE"
        state["chat"]["busy"] = False
        changed = True

    broadcast("line", {"line": line})
    if changed:
        broadcast("state", state)


def stop_worker():
    global worker_thread
    worker_stop.set()
    if worker_thread and worker_thread.is_alive():
        worker_thread.join(timeout=2.5)
    worker_stop.clear()
    live_connected_event.clear()


def run_replay(speed=25.0):
    state["com_connected"] = False
    state["chat"]["ready"] = False
    state["chat"]["phase"] = "REPLAY"
    reset_state(f"REPLAY {int(speed)}x", keep_chat=True)
    if not V4_LOG.exists():
        state["status"] = "LOG_MISSING"
        broadcast("state", state)
        return
    lines = V4_LOG.read_text(encoding="utf-8", errors="replace").splitlines()
    t0 = time.time()
    for line in lines:
        if worker_stop.is_set():
            return
        ingest_line(line, t0)
        if "DEEPSEEK_LAYER pos=0" in line:
            delay = max(0.06, 8.8 / speed)
        elif "BENCH_V4_BATCH16_DONE" in line:
            delay = max(0.2, 60.0 / speed)
        else:
            delay = 0.04
        end_t = time.time() + delay
        while time.time() < end_t:
            if worker_stop.is_set():
                return
            time.sleep(0.03)


def run_live(com_port="COM3", do_reset=False):
    global live_ser
    import serial

    live_connected_event.clear()
    state["mode"] = f"LIVE {com_port}"
    state["com_port"] = com_port
    state["status"] = "CONNECTING"
    state["chat"]["phase"] = "CONNECTING"
    broadcast("state", state)

    if do_reset:
        broadcast("line", {"line": f"[HOST] Resetting ESP32-S3 on {com_port} via RTC Watchdog..."})
        reset_pass_progress()
        try:
            import esptool
            esp = esptool.cmds.detect_chip(port=com_port, baud=115200, connect_mode="default_reset")
            esp.watchdog_reset()
        except Exception:
            pass
        time.sleep(1.8)

    ser = None
    for _ in range(12):
        if worker_stop.is_set():
            return
        try:
            ser = serial.Serial()
            ser.port = com_port
            ser.baudrate = 115200
            ser.timeout = 0.15
            ser.dtr = False
            ser.rts = False
            ser.open()
            break
        except Exception as e:
            broadcast("line", {"line": f"[HOST] Waiting for {com_port}... ({e})"})
            time.sleep(0.35)

    if not ser:
        state["com_connected"] = False
        state["status"] = "PORT_OPEN_FAIL"
        state["chat"]["phase"] = "DISCONNECTED"
        broadcast("state", state)
        return

    with ser_lock:
        live_ser = ser
    state["com_connected"] = True
    state["status"] = "COM_CONNECTED"
    live_connected_event.set()
    broadcast("line", {"line": f"[HOST] Connected to {com_port} @ 115200 — Sending PING handshake..."})
    broadcast("state", state)

    # Probe current ESP32-S3 status immediately!
    if not do_reset:
        send_serial_cmd("PING")

    t0 = time.time()
    buf = bytearray()
    last_ping = time.time()
    try:
        while not worker_stop.is_set():
            try:
                chunk = ser.read(ser.in_waiting or 1)
            except Exception as e:
                broadcast("line", {"line": f"[HOST] Serial read error: {e}"})
                break
            if chunk:
                buf.extend(chunk)
                while True:
                    idx = buf.find(b"\n")
                    if idx < 0:
                        break
                    line = bytes(buf[:idx]).decode("utf-8", errors="replace")
                    del buf[: idx + 1]
                    ingest_line(line, t0)
            elif not state["chat"]["ready"] and not state["chat"]["busy"] and time.time() - last_ping > 2.5:
                last_ping = time.time()
                send_serial_cmd("PING")
    finally:
        live_connected_event.clear()
        with ser_lock:
            live_ser = None
        state["com_connected"] = False
        state["chat"]["ready"] = False
        if state["chat"]["phase"] != "REPLAY":
            state["chat"]["phase"] = "DISCONNECTED"
        try:
            ser.close()
        except Exception:
            pass
        broadcast("state", state)


def ensure_live_connected(com_port="COM3"):
    global worker_thread
    if state["com_connected"] and live_ser is not None and live_ser.is_open:
        return True
    stop_worker()
    worker_thread = threading.Thread(target=run_live, args=(com_port, False), daemon=True)
    worker_thread.start()
    return live_connected_event.wait(timeout=3.5)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def _json(self, obj, code=200):
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self):
        n = int(self.headers.get("Content-Length", "0") or "0")
        if n <= 0:
            return {}
        raw = self.rfile.read(n)
        return json.loads(raw.decode("utf-8"))

    def do_POST(self):
        parsed = urlparse(self.path)

        if parsed.path == "/api/chat":
            try:
                body = self._read_json_body()
            except Exception as e:
                self._json({"ok": False, "error": f"Invalid JSON: {e}"}, 400)
                return

            prompt = str(body.get("prompt", "")).strip()
            if not prompt:
                self._json({"ok": False, "error": "请输入对话内容"}, 400)
                return
            max_gen = max(1, min(16, int(body.get("max_gen", 4))))
            fast_answer = bool(body.get("fast_answer", True))
            com = str(body.get("com", state.get("com_port", "COM3")))

            if state["chat"]["busy"]:
                self._json({"ok": False, "error": "ESP32-S3 正在计算上一条任务，请等待完成或先点击「中止当前生成」"}, 409)
                return

            if not ensure_live_connected(com):
                self._json({"ok": False, "error": f"无法打开 {com}，请确认 ESP32-S3 已插好 USB"}, 503)
                return

            prompt_ids = tokenizer.build_chat_prompt(
                prompt,
                fast_answer=fast_answer,
                max_prompt=state["chat"].get("max_prompt", 32),
            )
            cmd = f"CHAT {max_gen} " + " ".join(str(x) for x in prompt_ids)

            user_msg = {
                "id": next_msg_id(),
                "role": "user",
                "text": prompt,
                "token_ids": prompt_ids,
                "mode": "fast" if fast_answer else "think",
                "max_gen": max_gen,
                "ts": time.strftime("%H:%M:%S"),
            }
            asst_msg = {
                "id": next_msg_id(),
                "role": "assistant",
                "text": "",
                "token_ids": [],
                "tokens_detail": [],
                "mode": "fast" if fast_answer else "think",
                "status": "prefill",
                "max_gen": max_gen,
                "cur_step": 0,
                "total_s": 0.0,
                "ts": time.strftime("%H:%M:%S"),
            }
            state["chat"]["messages"].append(user_msg)
            state["chat"]["messages"].append(asst_msg)
            state["chat"]["messages"] = state["chat"]["messages"][-20:]

            ok, err = send_serial_cmd(cmd)
            if not ok:
                asst_msg["status"] = "aborted"
                asst_msg["text"] = f"[串口发送失败: {err}]"
                broadcast("state", state)
                self._json({"ok": False, "error": err}, 500)
                return

            broadcast("line", {"line": f"[PC → COM3] {cmd}"})
            broadcast("state", state)
            self._json({"ok": True, "prompt_ids": prompt_ids, "prompt_len": len(prompt_ids), "max_gen": max_gen})
            return

        if parsed.path == "/api/cmd":
            try:
                body = self._read_json_body()
            except Exception:
                body = {}
            c = str(body.get("cmd", "")).strip().upper()
            if c not in ("PING", "BENCH", "STOP"):
                self._json({"ok": False, "error": f"Unsupported cmd: {c}"}, 400)
                return
            if not ensure_live_connected(state.get("com_port", "COM3")):
                self._json({"ok": False, "error": "COM3 未连接"}, 503)
                return
            ok, err = send_serial_cmd(c)
            if ok:
                broadcast("line", {"line": f"[PC → COM3] {c}"})
            self._json({"ok": ok, "cmd": c, "error": None if ok else err})
            return

        if parsed.path == "/api/chat/clear":
            state["chat"]["messages"] = []
            broadcast("state", state)
            self._json({"ok": True})
            return

        self.send_error(404)

    def do_GET(self):
        global worker_thread
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            html = (BASE_DIR / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return

        if parsed.path in ("/code", "/code.html"):
            html = (BASE_DIR / "code.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return

        if parsed.path == "/api/source":
            sd_path = PROJECT_DIR / "fast_fw" / "main" / "fast_sd.c"
            pie_path = PROJECT_DIR / "fast_fw" / "main" / "pie_kernels.S"
            sd_all = sd_path.read_text(encoding="utf-8", errors="replace").splitlines() if sd_path.exists() else []
            pie_all = pie_path.read_text(encoding="utf-8", errors="replace").splitlines() if pie_path.exists() else []
            # Showcase lines 434..512 (CMD6 40MHz + bare-metal GPSPI2 64B FIFO)
            sd_slice = sd_all[433:515] if len(sd_all) > 515 else sd_all
            self._json({
                "fast_sd_start": 434,
                "fast_sd_lines": sd_slice,
                "pie_lines": pie_all,
            })
            return

        if parsed.path == "/api/state":
            self._json(state)
            return

        if parsed.path == "/api/events":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            q = queue.Queue(maxsize=256)
            with clients_lock:
                clients.append(q)
            try:
                init_msg = f"event: state\ndata: {json.dumps(state, ensure_ascii=False)}\n\n".encode("utf-8")
                self.wfile.write(init_msg)
                self.wfile.flush()
                while True:
                    try:
                        msg = q.get(timeout=15)
                        self.wfile.write(msg)
                        self.wfile.flush()
                    except queue.Empty:
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
            except Exception:
                pass
            finally:
                with clients_lock:
                    if q in clients:
                        clients.remove(q)
            return

        if parsed.path == "/api/start":
            qs = parse_qs(parsed.query)
            mode = qs.get("mode", ["replay"])[0]
            stop_worker()
            if mode == "live":
                com = qs.get("com", ["COM3"])[0]
                rst = qs.get("reset", ["0"])[0] == "1"
                worker_thread = threading.Thread(target=run_live, args=(com, rst), daemon=True)
            else:
                spd = float(qs.get("speed", ["25"])[0])
                worker_thread = threading.Thread(target=run_replay, args=(spd,), daemon=True)
            worker_thread.start()
            self._json({"ok": True, "mode": mode})
            return

        if parsed.path == "/api/stop":
            stop_worker()
            state["status"] = "STOPPED"
            broadcast("state", state)
            self._json({"ok": True})
            return

        self.send_error(404)


def main():
    global worker_thread
    # Preload V4 benchmark telemetry snapshot so KPIs look great immediately
    if V4_LOG.exists():
        t0 = time.time()
        for line in V4_LOG.read_text(encoding="utf-8", errors="replace").splitlines():
            ingest_line(line, t0)
        state["mode"] = "V4.1 交互版"
    # Auto-connect to live COM3 right away so interactive chat is ready immediately!
    worker_thread = threading.Thread(target=run_live, args=("COM3", False), daemon=True)
    worker_thread.start()

    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"ESP32-S3 DeepSeek-1.5B Live Dashboard + Serial Chat: http://127.0.0.1:{PORT}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
