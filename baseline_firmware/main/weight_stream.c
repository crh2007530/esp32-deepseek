#include "weight_stream.h"
#include <stdio.h>
#include <string.h>
#include <limits.h>
#include "esp_heap_caps.h"

esp_err_t er_weight_stream_open(er_weight_stream_t *s, const char *path,
                                size_t block_bytes, size_t input_dim,
                                size_t output_dim) {
    memset(s, 0, sizeof(*s));
    if (!path || !block_bytes || !input_dim || !output_dim ||
        block_bytes > SIZE_MAX / 2 || input_dim > SIZE_MAX / sizeof(int8_t) ||
        output_dim > SIZE_MAX / sizeof(int32_t)) return ESP_ERR_INVALID_ARG;
    s->file = fopen(path, "rb");
    if (!s->file) return ESP_FAIL;
    s->dma_bytes = block_bytes;
    s->block_bytes = block_bytes;
    s->input_dim = input_dim; s->output_dim = output_dim;
    s->dma_buf = heap_caps_malloc(block_bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_DMA);
    s->psram_buf = heap_caps_malloc(block_bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    s->activation = heap_caps_calloc(input_dim, sizeof(int8_t), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    s->accum = heap_caps_calloc(output_dim, sizeof(int32_t), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (!s->dma_buf || !s->psram_buf || !s->activation || !s->accum) {
        er_weight_stream_close(s); return ESP_ERR_NO_MEM;
    }
    return ESP_OK;
}
void er_weight_stream_close(er_weight_stream_t *s) {
    if (!s) return;
    if (s->file) fclose(s->file);
    heap_caps_free(s->dma_buf); heap_caps_free(s->psram_buf);
    heap_caps_free(s->activation); heap_caps_free(s->accum);
    memset(s, 0, sizeof(*s));
}
esp_err_t er_read_q4_block(er_weight_stream_t *s, uint64_t offset,
                           size_t bytes, size_t valid_values) {
    if (!s || !s->file || !bytes || bytes > SIZE_MAX / 2 ||
        bytes > s->dma_bytes || bytes > s->block_bytes ||
        valid_values > bytes * 2 || offset > LONG_MAX) return ESP_ERR_INVALID_ARG;
    if (fseek(s->file, (long)offset, SEEK_SET) != 0) return ESP_FAIL;
    if (fread(s->dma_buf, 1, bytes, s->file) != bytes) return ESP_FAIL;
    /* Separate SRAM I/O staging from PSRAM working set; this explicit copy is measurable. */
    memcpy(s->psram_buf, s->dma_buf, bytes);
    s->valid_values = valid_values;
    return ESP_OK;
}
int32_t er_q4_dot_loaded(const er_weight_stream_t *s, size_t n, const int8_t *x) {
    if (!s || !s->psram_buf || !x || n > s->valid_values || n > s->input_dim) return 0;
    int32_t sum = 0;
    for (size_t i = 0; i < n; ++i) {
        uint8_t b = s->psram_buf[i >> 1];
        int8_t q = (int8_t)((i & 1) ? (b >> 4) : (b & 0x0f));
        if (q & 8) q = (int8_t)(q - 16); // signed two's-complement nibble
        sum += (int32_t)q * x[i];
    }
    return sum;
}
