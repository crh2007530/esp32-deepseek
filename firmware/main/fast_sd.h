#pragma once
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
#include "esp_err.h"

typedef struct {
    uint32_t logical_sector;
    uint32_t phys_lba;
    uint32_t sector_count;
} SdExtent;

typedef struct {
    uint32_t freq_hz;
    uint32_t extent_count;
    uint64_t file_bytes;
    uint64_t bytes_read;
    uint32_t stream_starts;
    uint32_t stream_continuations;
    uint32_t crc_errors;
    uint32_t timeouts;
    uint32_t recoveries;
    double preflight_mbps;
} FastSdStats;

esp_err_t fast_sd_init(const char *fat_path, uint64_t expected_bytes);
esp_err_t fast_sd_read_aligned(uint32_t file_offset_aligned, uint8_t *dst_dma, uint32_t bytes_aligned);
void fast_sd_stop_stream(void);
void fast_sd_deinit(void);
FastSdStats fast_sd_get_stats(void);
void fast_sd_reset_io_counters(void);
