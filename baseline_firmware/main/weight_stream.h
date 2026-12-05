#pragma once
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include "esp_err.h"

typedef struct {
    FILE *file;
    uint8_t *dma_buf;      // internal DMA-capable SRAM
    uint8_t *psram_buf;    // decoded/staged block in PSRAM
    int8_t *activation;    // internal SRAM vector
    int32_t *accum;        // internal SRAM output
    size_t block_bytes, dma_bytes, input_dim, output_dim, valid_values;
} er_weight_stream_t;

esp_err_t er_weight_stream_open(er_weight_stream_t *s, const char *path,
                                size_t block_bytes, size_t input_dim,
                                size_t output_dim);
void er_weight_stream_close(er_weight_stream_t *s);
/* Format: each row-major block is packed signed INT4, low nibble first.
 * Each block is an independent byte range; caller supplies file offset. */
esp_err_t er_read_q4_block(er_weight_stream_t *s, uint64_t offset,
                           size_t bytes, size_t valid_values);
/* Demonstration kernel on the loaded block, not a full Transformer. */
int32_t er_q4_dot_loaded(const er_weight_stream_t *s, size_t n,
                         const int8_t *x);
