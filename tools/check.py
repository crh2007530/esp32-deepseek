import math
from pathlib import Path
import re
import sys

mode, log_path, ref_path = sys.argv[1:]
log = Path(log_path).read_text(encoding="utf-8")
ref = Path(ref_path).read_text(encoding="utf-8").splitlines()
if "DEEPSEEK_STATUS ESP_OK" not in log or f"DEEPSEEK_DONE mode={mode}" not in log:
    raise SystemExit("Board did not finish the requested test mode")

reference_layers = [line.split()[1:] for line in ref if line.startswith("LAYER ")]
reference_tokens = [line.split()[1:] for line in ref if line.startswith("TOKEN ")]
board_layers = re.findall(
    r"DEEPSEEK_LAYER pos=(\d+) layer=(\d+) first=(\S+) sample17=(\S+) sample777=(\S+) last=(\S+)", log)
board_tokens = re.findall(rf"DEEPSEEK_TOKEN mode={mode} pos=(\d+) id=(\d+) score=(\S+)", log)
assert len(board_layers) == len(reference_layers) > 0
assert len(board_tokens) == len(reference_tokens) > 0
max_error = 0
for expected, actual in zip(reference_layers, board_layers):
    assert tuple(expected[:2]) == actual[:2]
    for a, b in zip(map(float, actual[2:]), map(float, expected[2:])):
        assert math.isclose(a, b, rel_tol=2e-3, abs_tol=2e-4), (a, b)
        max_error = max(max_error, abs(a-b))
for expected, actual in zip(reference_tokens, board_tokens):
    assert tuple(expected[:2]) == actual[:2]
    assert math.isclose(float(expected[2]), float(actual[2]), rel_tol=2e-3, abs_tol=2e-4)
print(f"{mode}: matched {len(board_layers)} layer snapshots, max_abs_error={max_error:.8g}, {len(board_tokens)} argmax IDs")
