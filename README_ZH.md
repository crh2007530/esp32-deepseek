<div align="center">

# esp32-deepseek

### 仅用 4 根杜邦线，在 \$5（~30 元）ESP32-S3 上 **100% 本地跑通 1.06 GB DeepSeek-R1-1.5B** —— 裸写 40 MHz GPSPI2 + 手写 128-bit PIE SIMD 汇编，提速 **41.4×**。

[English](README.md) | [简体中文](README_ZH.md)

<br/>

![ESP32-S3 40MHz GPSPI2 + PIE SIMD 本地跑 DeepSeek-1.5B 实拍大屏](assets/demo.gif)

<sub><b>实机大屏回放：</b>4 根杜邦线外接 MicroSD 卡，40.00 MHz 裸写 GPSPI2 持续 3.150 MB/s 零 CRC 错误，Core 1 跑手写 128-bit PIE SIMD 汇编隐藏 94.6% 计算，全程 0 PC 代算。</sub>

</div>

---

## 五代真机实测演进总表（全部来自 `COM3` 原始串口日志）

同一块 ESP32-S3（240 MHz / 8 MB Octal PSRAM / 16 MB Flash）、同一张 4 GB FAT32 MicroSD 卡、同一套 4 根杜邦线（GPIO 39/40/41/42）、同一份逐字节未改动的 `1,066,227,008 B` `/sd/dseek.bin`：

| 版本 | 核心架构突破 | SPI 时钟 | 持续 SD 读速 | 单遍读卡耗时 | 纯计算/Token | **均摊每 Token 耗时** | 提速 | 原始串口日志 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **原基线** (`baseline_firmware/`) | FatFs VFS + 20 MHz 1-bit SDSPI + 单核标量 | 20.00 MHz | 1.310 MB/s | 708.1 s | 87.30 s | **796.21 s**（13分16秒） | 1.00× | 56 层匹配，`max_err=8.00e-5` |
| **Fast V1**（严格无损） | 零气泡 Raw `CMD18` + FAT32 Extent 表 + 566 KB Norm/Bias PSRAM 缓存 + **双核 Ping-Pong** | 26.67 MHz | 2.225 MB/s | 417.4 s | 93.88 s（隐藏 92.2 s） | **419.09 s**（6分59秒） | **1.90×** | [run_v1_fast.log](benchmarks/run_v1_fast.log) |
| **Fast V2**（严格无损） | + 4B 预扫描 + `delay_ns=12` GPIO 矩阵补偿 | 26.67 MHz | 2.394 MB/s | 388.0 s | 82.59 s（隐藏 80.9 s） | **389.75 s**（6分29秒） | **2.04×** | [run_v2_fast.log](benchmarks/run_v2_fast.log) |
| **Fast V3**（PIE Batch-8） | + **手写 ESP32-S3 128-bit PIE SIMD 汇编**（`ee.vmulas.s8.accx`）+ SRAM `Q8_0` 缓存 + 8-Token 并行 | 26.67 MHz | 2.351 MB/s | 394.9 s | 17.24 s（**5.06×**） | **50.16 s / tok**（`401.28 s` / 8 字） | **15.87×** | [run_v3_pie_batch8.log](benchmarks/run_v3_pie_batch8.log) |
| **Fast V4**（`firmware/`） | + **`CMD6` SD 高速模式解锁 40 MHz** + **裸写 `GPSPI2` 64B FIFO 寄存器** + **16-Token PIE SIMD 并行** | **40.00 MHz** | **3.150 MB/s** | **294.8 s**（4分55秒） | **14.97 s**（**5.83×**） | **19.24 s / tok**（`307.79 s` / 16 字） | **41.39×**（单遍 2.70×） | [run_v4_baremetal_batch16.log](benchmarks/run_v4_baremetal_batch16.log) |

> **客观说明**：`19.24 s / Token` 为 **Batch-16 均摊吞吐**（16 个 Token 共享同一遍 294.8 s 的 SD 权重流，总耗时 307.79 s）；单个串行解码 Token 仍需完整流式读取一遍 929 MB 权重（约 4 分 55 秒）。

---

## 核心技术亮点

1. **裸写 `GPSPI2` 40 MHz 高速驱动**（[`firmware/main/fast_sd.c`](firmware/main/fast_sd.c)）：
   - 绕开 FatFs 簇边界切分与 ESP-IDF `spi_master.c` 开销，发送 `CMD6` 切换 SD 高速模式，配合 `delay_ns=18` GPIO 矩阵采样补偿，在 4 根杜邦线上稳跑 `40.00 MHz`（ESP32-S3 SPI2 硬件极限），929 MB 全程 **0 CRC 错误、0 超时**。
2. **手写 128-bit PIE SIMD 向量汇编**（[`firmware/main/pie_kernels.S`](firmware/main/pie_kernels.S)）：
   - 利用 `ee.vmulas.s8.accx` 单指令 16 路 `int8 × int8` 乘加，将单 Token 计算压至 `14.97 s`（5.83× CPU 提速）。
3. **双核 Ping-Pong 隐藏 94.6% 计算耗时**（[`firmware/main/main.c`](firmware/main/main.c)）：
   - Core 0 专职 40 MHz 读卡填充 128 KB 内部 SRAM 乒乓缓冲，Core 1 同步执行 PIE SIMD 计算，239.53 s 计算中有 226.54 s 完全隐藏在读卡期间。

---

## 快速复现（3 步烧录）

1. **准备 MicroSD 卡**：格式化为 FAT32，将 DeepSeek-R1-Distill-Qwen-1.5B Q4 GGUF 放入根目录并命名为 `/dseek.bin`。
2. **接线（SPI2）**：`SCK=GPIO40`、`MOSI=GPIO41`、`MISO=GPIO39`、`CS=GPIO42`。**注意**：带 `AMS1117-3.3` 稳压芯片的 6 针 SD 模块必须接 **`5V`** 供电，接 `3.3V` 会导致欠压超时！
3. **编译与烧录（ESP-IDF v5.5+）**：
   ```bash
   cd firmware
   idf.py set-target esp32s3
   idf.py build
   idf.py -p COM3 flash monitor
   ```

---

## 开源协议

本项目代码采用 [MIT License](LICENSE) 开源。
