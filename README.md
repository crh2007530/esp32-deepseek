<div align="center">

# esp32-deepseek

### Run 1.06 GB DeepSeek-R1-1.5B 100% locally on a $5 ESP32-S3 over 4 Dupont wires — **41.4× faster** via bare-metal 40 MHz SPI + 128-bit PIE SIMD assembly.

[![ESP32-S3](https://img.shields.io/badge/MCU-ESP32--S3_(512KB_SRAM_%2B_8MB_PSRAM)-E7352C?logo=espressif)](#)
[![Speedup](https://img.shields.io/badge/Speedup-41.4%C3%97_(796s_%E2%86%92_19.2s%2Ftok)-16A34A)](#)
[![Zero Offload](https://img.shields.io/badge/PC_Offloading-0%25_(100%25_On--Device)-2563EB)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[English](README.md) | [简体中文](README_ZH.md)

<br/>

![ESP32-S3 running 1.06 GB DeepSeek-R1-1.5B at 40 MHz GPSPI2 + PIE SIMD](assets/demo.gif)

<sub><b>Live hardware telemetry (15× playback):</b> Streaming an unmodified 1.06 GB Q4 GGUF from MicroSD over 4 Dupont wires at <b>40.00 MHz GPSPI2 (3.150 MB/s, 0 CRC errors)</b> while Core 1 executes hand-written Xtensa 128-bit PIE SIMD assembly — hiding 94.6% of compute behind SD I/O.</sub>

</div>

---

## Why?

Most microcontroller LLM demos run 260K–15M parameter models that fit entirely in Flash or PSRAM.
**`esp32-deepseek`** breaks the 8 MB RAM wall by streaming an unmodified **1.06 GB (`1,066,227,008 B`) DeepSeek-R1-Distill-Qwen-1.5B Q4** model directly from a standard FAT32 MicroSD card over **4 plain Dupont wires (1-bit SPI)** — with **100% of the matrix math, RoPE, Attention, SwiGLU, and sampling executing on the ESP32-S3 itself**.

No PC offloading. No fake responses. Every layer activation and output token is verified against a bit-exact PC reference.

---

## 5-Generation Hardware Benchmark Evolution

All measurements were captured directly from `COM3` on the **exact same ESP32-S3 (240 MHz, 8 MB Octal PSRAM, 16 MB Flash)**, **same 4 GB FAT32 MicroSD card**, **same 4 Dupont wires (GPIO 39/40/41/42)**, and **same unmodified 1.06 GB `/sd/dseek.bin`**.

| Version | Key Architectural Breakthrough | SPI Clock | Sustained SD Read | Full-Model SD Pass | Compute / Token | **Amortized Time / Token** | Speedup | Verification (`COM3` Raw Log) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Baseline** (`baseline_firmware/`) | FatFs VFS + 20 MHz 1-bit SDSPI + single-core scalar FP32 | 20.00 MHz | 1.310 MB/s | 708.1 s | 87.30 s (serial) | **796.21 s** (13m 16s) | 1.00× | 56 layers matched, `max_err=8.00e-5` |
| **Fast V1** (Lossless) | Zero-bubble raw `CMD18` stream + FAT32 extent map + 566 KB Norm/Bias PSRAM cache + **Dual-Core Ping-Pong** | 26.67 MHz | 2.225 MB/s | 417.4 s | 93.88 s (92.2 s hidden) | **419.09 s** (6m 59s) | **1.90×** | `pos=0→198`, `pos=1→32313`, 1.86 GB 0 err ([log](benchmarks/run_v1_fast.log)) |
| **Fast V2** (Lossless) | + 4B token pre-scan + `delay_ns=12` GPIO matrix timing compensation | 26.67 MHz | 2.394 MB/s | 388.0 s | 82.59 s (80.9 s hidden) | **389.75 s** (6m 29s) | **2.04×** | Full 28 layers exact match, 0 err ([log](benchmarks/run_v2_fast.log)) |
| **Fast V3** (PIE Batch-8) | + **Hand-written Xtensa 128-bit PIE SIMD assembly** (`ee.vmulas.s8.accx`) + on-chip SRAM `Q8_0` cache + 8-token batch | 26.67 MHz | 2.351 MB/s | 394.9 s | 17.24 s / tok (**5.06×**) | **50.16 s / tok** (`401.28 s` / 8 tok) | **15.87×** | `198`/`32313` exact, `crc_err=0, to=0` ([log](benchmarks/run_v3_pie_batch8.log)) |
| **Fast V4** (`firmware/`) | + **`CMD6` SD High-Speed mode @ 40.00 MHz** + **bare-metal `GPSPI2` 64B FIFO register driver** + **16-token PIE SIMD batch** | **40.00 MHz** (SPI2 max!) | **3.150 MB/s** (peak 3.161) | **294.8 s** (4m 55s) | **14.97 s / tok** (**5.83×** CPU) | **19.24 s / tok** (`307.79 s` / 16 tok) | **41.39×** (2.70× single-pass) | `198`/`32313` exact, 929.2 MB `crc_err=0, to=0, rec=0` ([log](benchmarks/run_v4_baremetal_batch16.log)) |

> **Honest note on numbers**: `19.24 s / token` is the **amortized Batch-16 throughput** (16 parallel tokens sharing one 294.8 s SD weight pass, taking 307.79 s total). A single sequential decode token still requires streaming all 929 MB of weights once (~4m 55s on 1-bit 40 MHz SPI).

---

## Architecture: Hitting the Physical Ceiling of 4 Dupont Wires

```text
                        ┌──────────────────────────────────────────────────────┐
                        │                  ESP32-S3 (240 MHz)                  │
                        │                                                      │
 ┌────────────────┐     │  ┌─────────────────────┐    ┌─────────────────────┐  │
 │  MicroSD Card  │     │  │       Core 0        │    │       Core 1        │  │
 │  FAT32 (4 GB)  │40MHz│  │ Bare-Metal GPSPI2   │    │ 128-bit PIE SIMD    │  │
 │ /sd/dseek.bin  ├─────┼─►│ 64B FIFO + CMD6 HS  │    │ (pie_kernels.S)     │  │
 │ (1.06 GB Q4_0  │SPI2 │  │ Raw CMD18 Streaming │    │ ee.vmulas.s8.accx   │  │
 │  + Q6_K Head)  │     │  │ + Overlapped CRC16  │    │ Batch-16 Q4 × Q8    │  │
 └────────────────┘     │  └──────────┬──────────┘    └──────────▲──────────┘  │
                        │             │                          │             │
                        │             ▼   128 KB Internal SRAM   │             │
                        │             └──►[ Ping-Pong Buffer ]───┘             │
                        │                 + 161 KB Q8_0 Activations            │
                        │                 (94.6% compute hidden behind I/O!)   │
                        │                                                      │
                        │  ┌────────────────────────────────────────────────┐  │
                        │  │ 8 MB Octal PSRAM (5.25 MB still free!)         │  │
                        │  │ • 566 KB RMSNorm / Bias resident cache         │  │
                        │  │ • KV Cache + FP32 intermediate states          │  │
                        │  └────────────────────────────────────────────────┘  │
                        └──────────────────────────────────────────────────────┘
```

### Three Engineering Highlights
1. **Bare-Metal `GPSPI2` 40 MHz Driver (`firmware/main/fast_sd.c`)**:
   - Bypassed FatFs cluster-boundary fragmentation (which previously split 1 GB into `236,233` `CMD18` calls) using a read-only FAT32 physical extent table.
   - Issued SD `CMD6` to unlock **High-Speed mode** and drove ESP32-S3's `GPSPI2` at its maximum integer divider **`40.00 MHz` (80 MHz / 2)** with `delay_ns=18` GPIO Matrix sampling compensation.
   - Bypassed ESP-IDF `spi_master.c` transaction overhead by directly writing `GPSPI2` 64-byte hardware FIFO registers (`0.4 µs` 1-byte polling, overlapping 256-entry CRC16 calculation with SPI bursts), reaching **3.150 MB/s sustained** over 4 Dupont wires with **zero CRC errors across 929.2 MB**.
2. **Hand-Written Xtensa 128-bit PIE SIMD Assembly (`firmware/main/pie_kernels.S`)**:
   - Dynamically quantizes activations to `Q8_0` in zero-wait internal SRAM and computes 16-way `int8 × int8` MACs per instruction using `ee.vmulas.s8.accx` across up to 16 tokens in parallel.
   - Cuts compute time per token from **87.30 s → 14.97 s (5.83× CPU speedup)**.
3. **Dual-Core Ping-Pong Overlap (`firmware/main/main.c`)**:
   - Core 0 streams 64 KB weight tiles from SD into Ping/Pong internal SRAM buffers while Core 1 runs PIE SIMD matmul on the alternate buffer.
   - **226.54 s out of 239.53 s (94.6%)** of Batch-16 compute is completely hidden behind SD I/O!

---

## "No PC Offloading" Verification Proof

All raw UART logs are archived unmodified in [`benchmarks/`](benchmarks/):

- **V4 Full 28-Layer Run (`benchmarks/run_v4_baremetal_batch16.log`)**:
  ```text
  FAST_SD_READY_V4 freq_hz=40000000 delay_ns=18 preflight_MBps=3.161 extents=1 file_bytes=1066227008
  DEEPSEEK_SETUP mode=v4_baremetal_pie_batch16 elapsed_us=2782008 free_psram=5256800 free_int=70139
  ...
  DEEPSEEK_TOKEN mode=full pos=0 id=198 score=11.885099 elapsed_ms=19236.7
  DEEPSEEK_TOKEN mode=full pos=1 id=32313 score=18.128384 elapsed_ms=19236.7
  BENCH_V4_BATCH16_DONE K=16 total_s=307.787 per_token_s=19.237 sd_MBps=3.150 freq_hz=40000000 math_s=239.53 overlap_saved_s=226.54 crc_err=0 to=0 rec=0
  DEEPSEEK_DONE mode=full read_bytes=929200128
  ```
- **Bit-exact reference comparison**: Run [`tools/verify.py`](tools/verify.py) against [`benchmarks/reference-full-2token.txt`](benchmarks/reference-full-2token.txt) to check all 28 layers × 4 activation sample points (`first`, `sample17`, `sample777`, `last`) and greedy token IDs (`198`, `32313`).

---

## Hardware BOM (~$5) & Wiring

| Component | Spec | Notes |
|---|---|---|
| MCU Board | ESP32-S3-N16R8 (16 MB Flash, 8 MB Octal PSRAM) | ~$4 |
| MicroSD Adapter | 6-pin SPI MicroSD module | ~$0.5 |
| MicroSD Card | ≥ 4 GB FAT32 (contiguous `/sd/dseek.bin`) | Class 10 / UHS-I recommended |

### Wiring (SPI2 / GPIO Matrix)
| MicroSD Module Pin | ESP32-S3 GPIO | Important Note |
|---|---|---|
| `SCK` | `GPIO 40` | Keep Dupont wires short (≤ 10 cm) for 40 MHz |
| `MOSI` | `GPIO 41` | |
| `MISO` | `GPIO 39` | |
| `CS` | `GPIO 42` | |
| `VCC` | **`5V`** (or `3.3V` if bare module) | **Hardware gotcha**: 6-pin modules with an on-board `AMS1117-3.3` LDO **must** be powered from `5V`; feeding `3.3V` starves the card at ~2.2V and causes random timeouts! |
| `GND` | `GND` | |

---

## Quick Start (3 Steps)

### 1. Prepare the MicroSD Card
Format a MicroSD card as **FAT32** (ideally fresh so the file is stored in 1 contiguous extent) and copy your `DeepSeek-R1-Distill-Qwen-1.5B` Q4_0/Q6_K GGUF model to the root directory as:
```text
/dseek.bin
```

### 2. Build & Flash (ESP-IDF v5.5+)
```bash
cd firmware
idf.py set-target esp32s3
idf.py build
idf.py -p COM3 flash monitor
```
*(Replace `COM3` with your serial port, e.g. `/dev/ttyACM0` on Linux/macOS.)*

### 3. Optional: Launch Live Web Dashboard
```bash
cd dashboard
python server.py
```
Open `http://localhost:8765` to visualize live layer activations, SD throughput, and decoded tokens over serial.

---

## Repository Layout

```text
esp32-deepseek/
├── firmware/             # Flagship V4 firmware (40 MHz bare-metal GPSPI2 + 128-bit PIE SIMD + Dual-Core)
├── baseline_firmware/    # Original FatFs 20 MHz scalar baseline (for reproducible A/B comparison)
├── dashboard/            # Live serial visualizer & Qwen tokenizer web UI
├── tools/                # GGUF header parser, PC reference inference, and layer-by-layer verifier
├── benchmarks/           # Unmodified COM3 raw UART logs (V1–V4) and PC reference outputs
└── LICENSE               # MIT License
```

---

## License

MIT License — see [LICENSE](LICENSE) for details.
Model weights (`DeepSeek-R1-Distill-Qwen-1.5B`) follow their respective upstream license.
