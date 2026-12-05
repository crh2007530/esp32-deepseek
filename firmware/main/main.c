#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "driver/usb_serial_jtag.h"
#include "driver/usb_serial_jtag_vfs.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "fast_sd.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/semphr.h"
#include "freertos/task.h"

extern void pie_dot32_s8_xK(const int8_t *w32, const int8_t * const *x_ptrs, int K, int32_t *out);
extern void pie_dot16_s8_xK(const int8_t *w16, const int8_t * const *x_ptrs, int byte_off, int K, int32_t *out);

enum {
    DIM = 1536,
    FFN = 8960,
    HEAD = 128,
    HEADS = 12,
    KV_HEADS = 2,
    KDIM = HEAD * KV_HEADS,
    MAX_LAYERS = 28,
    CONTEXT = 48,
    MAX_BATCH = 16,
    MAX_PROMPT = 32,
    Q8_GROUPS_MAX = FFN / 32,
    TILE = 64 * 1024,
    ALIGN = 512,
    BOS = 151646,
    EOS_ID = 151643,
    EOT_ID = 151647,
};

enum { F32 = 0, Q4_0 = 2, Q6_K = 14 };

typedef struct {
    uint32_t offset, cols, rows, type, stride;
} Tensor;

typedef struct {
    Tensor norm, q, qb, k, kb, v, vb, o, ffn_norm, gate, up, down;
} Layer;

typedef struct {
    Tensor embedding, output, final_norm;
    int layer_count;
    Layer layers[MAX_LAYERS];
} Model;

#include "fixture.h"

typedef struct {
    float x[MAX_BATCH][DIM];
    float xnorm[MAX_BATCH][DIM];
    float tmp[MAX_BATCH][DIM];
    float q[MAX_BATCH][DIM];
    float gate[MAX_BATCH][FFN];
    float up[MAX_BATCH][FFN];
    float keys[MAX_LAYERS][CONTEXT][KDIM];
    float values[MAX_LAYERS][CONTEXT][KDIM];
    float cos_pos[MAX_BATCH][HEAD / 2];
    float sin_pos[MAX_BATCH][HEAD / 2];
} BatchState;

typedef struct {
    float norm[MAX_LAYERS][DIM];
    float qb[MAX_LAYERS][DIM];
    float kb[MAX_LAYERS][KDIM];
    float vb[MAX_LAYERS][KDIM];
    float ffn_norm[MAX_LAYERS][DIM];
    float final_norm[DIM];
} NormCache;

// Zero-wait-state internal SRAM buffer for Q8_0 quantized activations (16-byte aligned for PIE SIMD!)
typedef struct {
    int8_t *xq[MAX_BATCH];    // each FFN bytes (8960 B, 16-byte aligned in internal SRAM)
    float  *xs[MAX_BATCH];    // each FFN/32 floats (1120 B in internal SRAM)
} Q8Scratch;

typedef struct {
    int id;
    float score;
} Best;

typedef struct {
    uint8_t *buf[2];
    uint32_t req_offset;
    uint32_t req_needed;
    uint32_t req_carry;
    int req_slot;
    esp_err_t req_status;
    bool req_quit;

    uint32_t last_end_aligned;
    uint32_t last_transfer;
    int last_slot;

    uint64_t bytes_from_sd;
    int64_t io_busy_us;
    int64_t io_wait_us;
    int64_t math_us;
    uint32_t tiles_completed;

    SemaphoreHandle_t sem_req;
    SemaphoreHandle_t sem_done;
    TaskHandle_t io_task;
} PipeReader;

static void io_prefetch_task(void *arg) {
    PipeReader *r = (PipeReader *)arg;
    for (;;) {
        xSemaphoreTake(r->sem_req, portMAX_DELAY);
        if (r->req_quit) {
            xSemaphoreGive(r->sem_done);
            break;
        }
        const int64_t t0 = esp_timer_get_time();
        esp_err_t err = ESP_OK;
        if (r->req_needed > 0) {
            err = fast_sd_read_aligned(r->req_offset, r->buf[r->req_slot] + r->req_carry, r->req_needed);
        }
        r->io_busy_us += esp_timer_get_time() - t0;
        r->req_status = err;
        if (err == ESP_OK) {
            r->bytes_from_sd += r->req_needed;
            r->tiles_completed++;
            if ((r->tiles_completed & 31u) == 0) vTaskDelay(1);
        }
        xSemaphoreGive(r->sem_done);
    }
    vTaskDelete(NULL);
}

static bool pipe_init(PipeReader *r) {
    memset(r, 0, sizeof(*r));
    r->buf[0] = heap_caps_aligned_alloc(16, TILE, MALLOC_CAP_INTERNAL | MALLOC_CAP_DMA);
    r->buf[1] = heap_caps_aligned_alloc(16, TILE, MALLOC_CAP_INTERNAL | MALLOC_CAP_DMA);
    if (!r->buf[0] || !r->buf[1]) return false;
    r->sem_req = xSemaphoreCreateBinary();
    r->sem_done = xSemaphoreCreateBinary();
    r->last_slot = -1;
    if (!r->sem_req || !r->sem_done) return false;
    return xTaskCreatePinnedToCore(io_prefetch_task, "sd_io", 4096, r, configMAX_PRIORITIES - 3, &r->io_task, 0) == pdPASS;
}

static void pipe_deinit(PipeReader *r) {
    if (r->io_task) {
        r->req_quit = true;
        xSemaphoreGive(r->sem_req);
        xSemaphoreTake(r->sem_done, pdMS_TO_TICKS(5000));
        r->io_task = NULL;
    }
    if (r->sem_req) vSemaphoreDelete(r->sem_req);
    if (r->sem_done) vSemaphoreDelete(r->sem_done);
    heap_caps_free(r->buf[0]);
    heap_caps_free(r->buf[1]);
    memset(r, 0, sizeof(*r));
}

static bool q8_init(Q8Scratch *q) {
    memset(q, 0, sizeof(*q));
    for (int b = 0; b < MAX_BATCH; ++b) {
        q->xq[b] = heap_caps_aligned_alloc(16, FFN, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
        if (!q->xq[b]) q->xq[b] = heap_caps_aligned_alloc(16, FFN, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
        q->xs[b] = heap_caps_aligned_alloc(16, Q8_GROUPS_MAX * sizeof(float), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
        if (!q->xs[b]) q->xs[b] = heap_caps_aligned_alloc(16, Q8_GROUPS_MAX * sizeof(float), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
        if (!q->xq[b] || !q->xs[b]) return false;
    }
    return true;
}

static void q8_deinit(Q8Scratch *q) {
    for (int b = 0; b < MAX_BATCH; ++b) {
        heap_caps_free(q->xq[b]);
        heap_caps_free(q->xs[b]);
    }
    memset(q, 0, sizeof(*q));
}

static uint32_t pipe_submit(PipeReader *r, int slot, uint32_t offset, uint32_t size) {
    const uint32_t base = offset & ~(ALIGN - 1u);
    const uint32_t skip = offset - base;
    uint32_t transfer = (skip + size + ALIGN - 1u) & ~(ALIGN - 1u);
    const uint32_t max_aligned = (DS_GGUF_BYTES + ALIGN - 1u) & ~(ALIGN - 1u);
    if (base + transfer > max_aligned) transfer = max_aligned - base;

    uint32_t carry = 0;
    if (r->last_slot >= 0 && r->last_transfer >= ALIGN &&
        base + ALIGN == r->last_end_aligned && transfer >= ALIGN) {
        carry = ALIGN;
        memcpy(r->buf[slot], r->buf[r->last_slot] + r->last_transfer - ALIGN, ALIGN);
    }

    r->req_slot = slot;
    r->req_carry = carry;
    r->req_offset = base + carry;
    r->req_needed = transfer - carry;
    r->last_end_aligned = base + transfer;
    r->last_transfer = transfer;
    r->last_slot = slot;

    xSemaphoreGive(r->sem_req);
    return skip;
}

static bool pipe_wait(PipeReader *r) {
    const int64_t t0 = esp_timer_get_time();
    xSemaphoreTake(r->sem_done, portMAX_DELAY);
    r->io_wait_us += esp_timer_get_time() - t0;
    return r->req_status == ESP_OK;
}

static const uint8_t *pipe_read_sync(PipeReader *r, uint32_t offset, uint32_t size) {
    const int slot = (r->last_slot == 0) ? 1 : 0;
    const uint32_t skip = pipe_submit(r, slot, offset, size);
    if (!pipe_wait(r)) return NULL;
    return r->buf[slot] + skip;
}

static inline float f16_fast(const uint8_t *p) {
    const uint16_t bits = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
    const uint32_t sign = ((uint32_t)bits & 0x8000u) << 16;
    const uint32_t exponent = (bits >> 10) & 31u;
    const uint32_t fraction = bits & 1023u;
    if (__builtin_expect(exponent == 0, 0)) {
        return ldexpf(sign ? -(float)fraction : (float)fraction, -24);
    }
    const uint32_t expanded = sign | ((exponent == 31u ? 255u : exponent + 112u) << 23) | (fraction << 13);
    float result;
    memcpy(&result, &expanded, sizeof(result));
    return result;
}

static void q4_row(const uint8_t *packed, float *row, int cols) {
    for (int col = 0; col < cols; col += 32, packed += 18) {
        const float scale = f16_fast(packed);
        for (int j = 0; j < 16; ++j) {
            const unsigned q = packed[2 + j];
            row[col + j] = scale * ((int)(q & 15u) - 8);
            row[col + 16 + j] = scale * ((int)(q >> 4) - 8);
        }
    }
}

// ── Quantize K activation vectors into internal-SRAM Q8_0 (32-elem blocks) for PIE SIMD ──
static void quantize_q8_batch(const float *x_ptrs[MAX_BATCH], int cols, int K, Q8Scratch *q) {
    const int groups = cols / 32;
    for (int b = 0; b < K; ++b) {
        const float *x = x_ptrs[b];
        int8_t *xq = q->xq[b];
        float *xs = q->xs[b];
        for (int g = 0; g < groups; ++g, x += 32, xq += 32) {
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) {
                float a = fabsf(x[j]);
                if (a > amax) amax = a;
            }
            if (amax == 0.0f) {
                xs[g] = 0.0f;
                memset(xq, 0, 32);
            } else {
                const float d = amax * (1.0f / 127.0f);
                const float inv_d = 127.0f / amax;
                xs[g] = d;
                for (int j = 0; j < 32; ++j) {
                    int v = (int)lrintf(x[j] * inv_d);
                    if (v > 127) v = 127;
                    else if (v < -127) v = -127;
                    xq[j] = (int8_t)v;
                }
            }
        }
    }
}

// ── ESP32-S3 128-bit PIE SIMD Q4_0 x Q8_0 across K=1..8 tokens simultaneously! ──
static void dot_q4_pie_xK(const uint8_t * __restrict packed, const Q8Scratch *q, int cols, int K, float outK[MAX_BATCH]) {
    float sums[MAX_BATCH] = {0};
    int8_t w32[32] __attribute__((aligned(16)));
    int32_t dots[MAX_BATCH];
    const int8_t *xcur[MAX_BATCH];
    const int groups = cols / 32;

    for (int g = 0; g < groups; ++g, packed += 18) {
        const uint8_t *qs = packed + 2;
        for (int j = 0; j < 16; ++j) {
            const unsigned byte = qs[j];
            w32[j]      = (int8_t)((int)(byte & 15u) - 8);
            w32[j + 16] = (int8_t)((int)(byte >> 4)  - 8);
        }
        const int boff = g * 32;
        for (int b = 0; b < K; ++b) xcur[b] = q->xq[b] + boff;
        pie_dot32_s8_xK(w32, xcur, K, dots);

        const float wsc = f16_fast(packed);
        for (int b = 0; b < K; ++b) {
            sums[b] += (float)dots[b] * (wsc * q->xs[b][g]);
        }
    }
    for (int b = 0; b < K; ++b) outK[b] = sums[b];
}

// ── ESP32-S3 128-bit PIE SIMD Q6_K x Q8_0 across K=1..8 tokens simultaneously! ──
static void dot_q6_pie_xK(const uint8_t * __restrict packed, const Q8Scratch *q, int cols, int K, float outK[MAX_BATCH]) {
    float sums[MAX_BATCH] = {0};
    int8_t w16[16] __attribute__((aligned(16)));
    int32_t d0[MAX_BATCH], d1[MAX_BATCH];
    const int8_t *xbase[MAX_BATCH];
    for (int b = 0; b < K; ++b) xbase[b] = q->xq[b];

    for (int col = 0; col < cols; col += 256, packed += 210) {
        const float scale = f16_fast(packed + 208);
        for (int half = 0; half < 2; ++half) {
            const uint8_t *lo = packed + 64 * half;
            const uint8_t *hi = packed + 128 + 32 * half;
            const int8_t *sc = (const int8_t *)(packed + 192 + 8 * half);
            const int hcol = col + 128 * half;
            for (int group = 0; group < 4; ++group) {
                const int offset = (group & 1) * 32;
                const int shift = (group >> 1) * 4;
                const int hshift = 2 * group;
                const uint8_t *logp = lo + offset;
                const int gcol = hcol + 32 * group;
                const int g_idx = gcol / 32;

                // Chunk 0 (16 weights)
                for (int j = 0; j < 16; ++j) {
                    const int v = (int)((logp[j] >> shift) & 15u) + (int)(((hi[j] >> hshift) & 3u) << 4) - 32;
                    w16[j] = (int8_t)v;
                }
                pie_dot16_s8_xK(w16, xbase, gcol, K, d0);

                // Chunk 1 (16 weights)
                for (int j = 0; j < 16; ++j) {
                    const int jj = j + 16;
                    const int v = (int)((logp[jj] >> shift) & 15u) + (int)(((hi[jj] >> hshift) & 3u) << 4) - 32;
                    w16[j] = (int8_t)v;
                }
                pie_dot16_s8_xK(w16, xbase, gcol + 16, K, d1);

                const int32_t c0 = (int32_t)sc[2 * group];
                const int32_t c1 = (int32_t)sc[2 * group + 1];
                for (int b = 0; b < K; ++b) {
                    const int32_t acc = c0 * d0[b] + c1 * d1[b];
                    sums[b] += (float)acc * (scale * q->xs[b][g_idx]);
                }
            }
        }
    }
    for (int b = 0; b < K; ++b) outK[b] = sums[b];
}

static bool project_pie_pipelined(PipeReader *r, Tensor w,
                                  const float *x_ptrs[MAX_BATCH],
                                  float *out_ptrs[MAX_BATCH],
                                  Best *bests, int K, Q8Scratch *q8) {
    if (w.type != Q4_0 && w.type != Q6_K) return false;
    const int rows_tile = (TILE - 2 * ALIGN) / (int)w.stride;
    const int total_rows = (int)w.rows;
    if (total_rows <= 0) return true;

    // Submit tile 0 immediately BEFORE quantizing x so Core 0 starts SD DMA right away!
    int cur_first = 0;
    int cur_count = total_rows < rows_tile ? total_rows : rows_tile;
    int cur_slot = (r->last_slot == 0) ? 1 : 0;
    uint32_t cur_skip = pipe_submit(r, cur_slot, w.offset, (uint32_t)cur_count * w.stride);

    // Quantize K activations into internal-SRAM Q8_0 while tile 0 is in flight on SPI!
    {
        const int64_t q0 = esp_timer_get_time();
        quantize_q8_batch(x_ptrs, (int)w.cols, K, q8);
        r->math_us += esp_timer_get_time() - q0;
    }

    float scK[MAX_BATCH];
    while (cur_first < total_rows) {
        if (!pipe_wait(r)) return false;

        const int next_first = cur_first + cur_count;
        int next_count = 0;
        int next_slot = cur_slot ^ 1;
        uint32_t next_skip = 0;
        if (next_first < total_rows) {
            const int rem = total_rows - next_first;
            next_count = rem < rows_tile ? rem : rows_tile;
            next_skip = pipe_submit(r, next_slot, w.offset + (uint32_t)next_first * w.stride,
                                    (uint32_t)next_count * w.stride);
        }

        const int64_t m0 = esp_timer_get_time();
        const uint8_t *packed = r->buf[cur_slot] + cur_skip;
        if (w.type == Q4_0) {
            for (int i = 0; i < cur_count; ++i, packed += w.stride) {
                dot_q4_pie_xK(packed, q8, (int)w.cols, K, scK);
                if (out_ptrs) {
                    for (int b = 0; b < K; ++b) out_ptrs[b][cur_first + i] = scK[b];
                } else if (bests) {
                    for (int b = 0; b < K; ++b) {
                        if (scK[b] > bests[b].score) bests[b] = (Best){cur_first + i, scK[b]};
                    }
                }
            }
        } else {
            for (int i = 0; i < cur_count; ++i, packed += w.stride) {
                dot_q6_pie_xK(packed, q8, (int)w.cols, K, scK);
                if (out_ptrs) {
                    for (int b = 0; b < K; ++b) out_ptrs[b][cur_first + i] = scK[b];
                } else if (bests) {
                    for (int b = 0; b < K; ++b) {
                        if (scK[b] > bests[b].score) bests[b] = (Best){cur_first + i, scK[b]};
                    }
                }
            }
        }
        r->math_us += esp_timer_get_time() - m0;

        cur_first = next_first;
        cur_count = next_count;
        cur_slot = next_slot;
        cur_skip = next_skip;
    }
    return true;
}

static bool preload_norm_cache(PipeReader *r, const Model *m, NormCache *nc) {
    for (int i = 0; i < m->layer_count; ++i) {
        const Layer *l = &m->layers[i];
        const uint8_t *p;
        if (!(p = pipe_read_sync(r, l->norm.offset, l->norm.stride))) return false;
        memcpy(nc->norm[i], p, l->norm.stride);
        if (!(p = pipe_read_sync(r, l->qb.offset, l->qb.stride))) return false;
        memcpy(nc->qb[i], p, l->qb.stride);
        if (!(p = pipe_read_sync(r, l->kb.offset, l->kb.stride))) return false;
        memcpy(nc->kb[i], p, l->kb.stride);
        if (!(p = pipe_read_sync(r, l->vb.offset, l->vb.stride))) return false;
        memcpy(nc->vb[i], p, l->vb.stride);
        if (!(p = pipe_read_sync(r, l->ffn_norm.offset, l->ffn_norm.stride))) return false;
        memcpy(nc->ffn_norm[i], p, l->ffn_norm.stride);
    }
    const uint8_t *pf = pipe_read_sync(r, m->final_norm.offset, m->final_norm.stride);
    if (!pf) return false;
    memcpy(nc->final_norm, pf, m->final_norm.stride);
    return true;
}

static void normalize_batch(const float *weight, BatchState *s, int K, int64_t *math_us) {
    const int64_t m0 = esp_timer_get_time();
    for (int b = 0; b < K; ++b) {
        float squared = 0.0f;
        for (int i = 0; i < DIM; ++i) squared += s->x[b][i] * s->x[b][i];
        const float scale = 1.0f / sqrtf(squared / DIM + 1e-6f);
        for (int i = 0; i < DIM; ++i) s->xnorm[b][i] = s->x[b][i] * weight[i] * scale;
    }
    *math_us += esp_timer_get_time() - m0;
}

static void rotate_vec(float *x, const float *cos_p, const float *sin_p, int heads) {
    for (int head = 0; head < heads; ++head, x += HEAD) {
        for (int i = 0; i < HEAD / 2; ++i) {
            const float a = x[i], b = x[i + HEAD / 2];
            x[i] = a * cos_p[i] - b * sin_p[i];
            x[i + HEAD / 2] = b * cos_p[i] + a * sin_p[i];
        }
    }
}

static void attend_batch(BatchState *s, int layer, int pos_start, int K) {
    const float inv_sqrt_head = 1.0f / sqrtf((float)HEAD);
    for (int b = 0; b < K; ++b) {
        const int pos = pos_start + b;
        rotate_vec(s->q[b], s->cos_pos[b], s->sin_pos[b], HEADS);
        rotate_vec(s->keys[layer][pos], s->cos_pos[b], s->sin_pos[b], KV_HEADS);
    }
    for (int b = 0; b < K; ++b) {
        const int pos = pos_start + b;
        for (int h = 0; h < HEADS; ++h) {
            const int khead = h / (HEADS / KV_HEADS);
            const float *q = s->q[b] + h * HEAD;
            float *out = s->xnorm[b] + h * HEAD;
            float scores[CONTEXT];
            float best = -INFINITY;
            for (int step = 0; step <= pos; ++step) {
                const float *k = s->keys[layer][step] + khead * HEAD;
                float score = 0.0f;
                for (int i = 0; i < HEAD; ++i) score += q[i] * k[i];
                scores[step] = score * inv_sqrt_head;
                if (scores[step] > best) best = scores[step];
            }
            float sum = 0.0f;
            for (int step = 0; step <= pos; ++step) {
                scores[step] = expf(scores[step] - best);
                sum += scores[step];
            }
            memset(out, 0, HEAD * sizeof(float));
            const float inv_sum = 1.0f / sum;
            for (int step = 0; step <= pos; ++step) {
                const float *v = s->values[layer][step] + khead * HEAD;
                const float weight = scores[step] * inv_sum;
                for (int i = 0; i < HEAD; ++i) out[i] += weight * v[i];
            }
        }
    }
}

static volatile bool g_busy = false;
static volatile bool g_abort = false;
static volatile int g_cur_layer = -1;
static volatile const char *g_phase = "BOOT";
static QueueHandle_t g_cmd_queue = NULL;

typedef enum {
    CMD_BENCH = 1,
    CMD_CHAT = 2,
} CmdType;

typedef struct {
    CmdType type;
    int max_gen;
    int prompt_len;
    int prompt[MAX_PROMPT];
} SerialCmd;

static bool forward_batch_pie(PipeReader *r, const Model *m, const NormCache *nc,
                              BatchState *s, Q8Scratch *q8, const int *tokens,
                              int pos_start, int K, Best *bests,
                              bool compute_output, bool verbose_two_slots) {
    if (K < 1 || K > MAX_BATCH || pos_start < 0 || pos_start + K > CONTEXT) return false;
    const uint64_t pass_b0 = r->bytes_from_sd;
    const Tensor emb = m->embedding;
    for (int b = 0; b < K; ++b) {
        if (tokens[b] < 0 || tokens[b] >= (int)emb.rows) return false;
        const uint8_t *packed = pipe_read_sync(r, emb.offset + (uint32_t)tokens[b] * emb.stride, emb.stride);
        if (!packed) return false;
        const int64_t m0 = esp_timer_get_time();
        q4_row(packed, s->x[b], DIM);
        const int pos = pos_start + b;
        for (int i = 0; i < HEAD / 2; ++i) {
            const float angle = (float)pos * powf(10000.0f, -2.0f * (float)i / (float)HEAD);
            s->cos_pos[b][i] = cosf(angle);
            s->sin_pos[b][i] = sinf(angle);
        }
        r->math_us += esp_timer_get_time() - m0;
    }

    const float *xnorm_ptrs[MAX_BATCH], *gate_ptrs[MAX_BATCH];
    float *q_ptrs[MAX_BATCH], *k_ptrs[MAX_BATCH], *v_ptrs[MAX_BATCH];
    float *tmp_ptrs[MAX_BATCH], *gout_ptrs[MAX_BATCH], *uout_ptrs[MAX_BATCH];
    for (int b = 0; b < K; ++b) {
        xnorm_ptrs[b] = s->xnorm[b];
        gate_ptrs[b] = s->gate[b];
        q_ptrs[b] = s->q[b];
        tmp_ptrs[b] = s->tmp[b];
        gout_ptrs[b] = s->gate[b];
        uout_ptrs[b] = s->up[b];
    }

    for (int i = 0; i < m->layer_count; ++i) {
        if (g_abort) return false;
        g_cur_layer = i;
        const int64_t lt0 = esp_timer_get_time();
        const Layer *l = &m->layers[i];
        for (int b = 0; b < K; ++b) {
            k_ptrs[b] = s->keys[i][pos_start + b];
            v_ptrs[b] = s->values[i][pos_start + b];
        }

        normalize_batch(nc->norm[i], s, K, &r->math_us);
        if (!project_pie_pipelined(r, l->q, xnorm_ptrs, q_ptrs, NULL, K, q8) ||
            !project_pie_pipelined(r, l->k, xnorm_ptrs, k_ptrs, NULL, K, q8) ||
            !project_pie_pipelined(r, l->v, xnorm_ptrs, v_ptrs, NULL, K, q8)) return false;

        int64_t m0 = esp_timer_get_time();
        for (int b = 0; b < K; ++b) {
            for (int j = 0; j < DIM; ++j) s->q[b][j] += nc->qb[i][j];
            for (int j = 0; j < KDIM; ++j) k_ptrs[b][j] += nc->kb[i][j];
            for (int j = 0; j < KDIM; ++j) v_ptrs[b][j] += nc->vb[i][j];
        }
        attend_batch(s, i, pos_start, K);
        r->math_us += esp_timer_get_time() - m0;

        if (!project_pie_pipelined(r, l->o, xnorm_ptrs, tmp_ptrs, NULL, K, q8)) return false;
        m0 = esp_timer_get_time();
        for (int b = 0; b < K; ++b) {
            for (int j = 0; j < DIM; ++j) s->x[b][j] += s->tmp[b][j];
        }
        r->math_us += esp_timer_get_time() - m0;

        normalize_batch(nc->ffn_norm[i], s, K, &r->math_us);
        if (!project_pie_pipelined(r, l->gate, xnorm_ptrs, gout_ptrs, NULL, K, q8) ||
            !project_pie_pipelined(r, l->up, xnorm_ptrs, uout_ptrs, NULL, K, q8)) return false;

        m0 = esp_timer_get_time();
        for (int b = 0; b < K; ++b) {
            for (int j = 0; j < FFN; ++j) s->gate[b][j] *= s->up[b][j] / (1.0f + expf(-s->gate[b][j]));
        }
        r->math_us += esp_timer_get_time() - m0;

        if (!project_pie_pipelined(r, l->down, gate_ptrs, tmp_ptrs, NULL, K, q8)) return false;
        m0 = esp_timer_get_time();
        for (int b = 0; b < K; ++b) {
            for (int j = 0; j < DIM; ++j) s->x[b][j] += s->tmp[b][j];
        }
        r->math_us += esp_timer_get_time() - m0;

        const double ms = (esp_timer_get_time() - lt0) / 1000.0;
        const uint64_t pass_read = r->bytes_from_sd - pass_b0;
        const int report_cnt = (verbose_two_slots && K >= 2) ? 2 : 1;
        for (int b = 0; b < report_cnt; ++b) {
            printf("DEEPSEEK_LAYER pos=%d layer=%d first=%.8g sample17=%.8g sample777=%.8g last=%.8g read_bytes=%" PRIu64 " elapsed_ms=%.1f\n",
                   pos_start + b, i, s->x[b][0], s->x[b][17], s->x[b][777], s->x[b][DIM - 1],
                   pass_read, ms);
        }
        fflush(stdout);
    }

    if (!compute_output) return true;
    if (g_abort) return false;
    g_cur_layer = 28;
    for (int b = 0; b < K; ++b) bests[b] = (Best){-1, -INFINITY};
    normalize_batch(nc->final_norm, s, K, &r->math_us);
    if (!project_pie_pipelined(r, m->output, xnorm_ptrs, NULL, bests, K, q8)) return false;
    return bests[0].id >= 0 && isfinite(bests[0].score);
}

static void handle_serial_line(char *line) {
    while (*line == ' ' || *line == '\t') ++line;
    size_t len = strlen(line);
    while (len > 0 && (line[len - 1] == '\r' || line[len - 1] == '\n' || line[len - 1] == ' ' || line[len - 1] == '\t')) {
        line[--len] = '\0';
    }
    if (len == 0) return;

    if (strcmp(line, "PING") == 0) {
        const FastSdStats sds = fast_sd_get_stats();
        printf("PONG busy=%d freq_hz=%" PRIu32 " layer=%d phase=%s\n",
               g_busy ? 1 : 0, sds.freq_hz, (int)g_cur_layer, (const char *)g_phase);
        fflush(stdout);
        return;
    }

    if (strcmp(line, "STOP") == 0) {
        g_abort = true;
        printf("ACK_STOP\n");
        fflush(stdout);
        return;
    }

    if (strcmp(line, "BENCH") == 0) {
        if (g_busy) {
            printf("ERR_BUSY phase=%s\n", (const char *)g_phase);
            fflush(stdout);
            return;
        }
        SerialCmd cmd = { .type = CMD_BENCH };
        if (xQueueSend(g_cmd_queue, &cmd, 0) == pdTRUE) {
            printf("ACK_BENCH\n");
        } else {
            printf("ERR_QUEUE_FULL\n");
        }
        fflush(stdout);
        return;
    }

    if (strncmp(line, "CHAT ", 5) == 0) {
        if (g_busy) {
            printf("ERR_BUSY phase=%s\n", (const char *)g_phase);
            fflush(stdout);
            return;
        }
        SerialCmd cmd;
        memset(&cmd, 0, sizeof(cmd));
        cmd.type = CMD_CHAT;
        char *p = line + 5;
        char *end = NULL;
        long mg = strtol(p, &end, 10);
        if (end == p || mg < 1) {
            printf("ERR_CHAT_PARSE bad_max_gen\n");
            fflush(stdout);
            return;
        }
        cmd.max_gen = (int)mg;
        p = end;
        while (*p && cmd.prompt_len < MAX_PROMPT) {
            while (*p == ' ' || *p == '\t') ++p;
            if (!*p) break;
            long tid = strtol(p, &end, 10);
            if (end == p) break;
            if (tid >= 0 && tid < (long)deepseek_full.embedding.rows) {
                cmd.prompt[cmd.prompt_len++] = (int)tid;
            }
            p = end;
        }
        if (cmd.prompt_len < 1) {
            printf("ERR_CHAT_PARSE empty_prompt\n");
            fflush(stdout);
            return;
        }
        if (cmd.prompt_len + cmd.max_gen > CONTEXT) {
            cmd.max_gen = CONTEXT - cmd.prompt_len;
            if (cmd.max_gen < 1) cmd.max_gen = 1;
        }
        if (xQueueSend(g_cmd_queue, &cmd, 0) == pdTRUE) {
            printf("ACK_CHAT prompt_len=%d max_gen=%d\n", cmd.prompt_len, cmd.max_gen);
        } else {
            printf("ERR_QUEUE_FULL\n");
        }
        fflush(stdout);
        return;
    }

    printf("ERR_CMD unknown=%.64s\n", line);
    fflush(stdout);
}

static void serial_rx_task(void *arg) {
    (void)arg;
    char line[512];
    size_t pos = 0;
    uint8_t rx[64];
    for (;;) {
        int n = usb_serial_jtag_read_bytes(rx, sizeof(rx), pdMS_TO_TICKS(50));
        if (n <= 0) continue;
        for (int i = 0; i < n; ++i) {
            const char c = (char)rx[i];
            if (c == '\n' || c == '\r') {
                if (pos > 0) {
                    line[pos] = '\0';
                    handle_serial_line(line);
                    pos = 0;
                }
            } else if (pos + 1 < sizeof(line)) {
                line[pos++] = c;
            }
        }
    }
}

static void run_bench_cmd(PipeReader *reader, const NormCache *nc, BatchState *state, Q8Scratch *q8) {
    g_busy = true;
    g_abort = false;
    g_phase = "BENCH";
    g_cur_layer = -1;
    memset(state, 0, sizeof(BatchState));

    const int64_t t0 = esp_timer_get_time();
    const int64_t io0 = reader->io_busy_us, math0 = reader->math_us;
    const uint64_t b0 = reader->bytes_from_sd;
    fast_sd_reset_io_counters();

    int batch16[16] = {
        BOS, 198, 32313, 198, BOS, 198, 32313, 198,
        BOS, 198, 32313, 198, BOS, 198, 32313, 198
    };
    Best best16[16];
    printf("BENCH_V4_BATCH16_START K=16\n");
    fflush(stdout);

    if (forward_batch_pie(reader, &deepseek_full, nc, state, q8, batch16, 0, 16, best16, true, true)) {
        const int64_t el = esp_timer_get_time() - t0;
        const int64_t io = reader->io_busy_us - io0;
        const int64_t ma = reader->math_us - math0;
        const uint64_t sb = reader->bytes_from_sd - b0;
        const FastSdStats sds = fast_sd_get_stats();
        for (int b = 0; b < 4; ++b) {
            printf("DEEPSEEK_TOKEN mode=full pos=%d id=%d score=%.8g elapsed_ms=%.1f\n",
                   b, best16[b].id, best16[b].score, (el / 16.0) / 1000.0);
        }
        printf("BENCH_V4_BATCH16_DONE K=16 total_s=%.3f per_token_s=%.3f sd_MBps=%.3f freq_hz=%" PRIu32 " math_s=%.2f overlap_saved_s=%.2f crc_err=%" PRIu32 " to=%" PRIu32 " rec=%" PRIu32 "\n",
               el / 1e6, (el / 16.0) / 1e6, io > 0 ? (double)sb / (double)io : 0.0,
               sds.freq_hz, ma / 1e6, ((io + ma) - el) / 1e6,
               sds.crc_errors, sds.timeouts, sds.recoveries);
        printf("DEEPSEEK_DONE mode=full read_bytes=%" PRIu64 "\n", sb);
        fflush(stdout);
    } else {
        printf("BENCH_ABORTED aborted=%d\n", g_abort ? 1 : 0);
        fflush(stdout);
    }
}

static void run_chat_cmd(PipeReader *reader, const NormCache *nc, BatchState *state, Q8Scratch *q8, const SerialCmd *cmd) {
    g_busy = true;
    g_abort = false;
    g_phase = "PREFILL";
    g_cur_layer = -1;
    memset(state, 0, sizeof(BatchState));
    fast_sd_reset_io_counters();

    const int64_t chat_t0 = esp_timer_get_time();
    const int64_t pre_io0 = reader->io_busy_us;
    const uint64_t pre_b0 = reader->bytes_from_sd;
    printf("CHAT_START prompt_len=%d max_gen=%d\n", cmd->prompt_len, cmd->max_gen);
    fflush(stdout);

    Best bests[MAX_BATCH];
    Best first = {-1, -INFINITY};
    bool ok = true;
    int off = 0;
    while (off < cmd->prompt_len) {
        int chunk_k = cmd->prompt_len - off;
        if (chunk_k > MAX_BATCH) chunk_k = MAX_BATCH;
        const bool is_last = (off + chunk_k >= cmd->prompt_len);
        if (!forward_batch_pie(reader, &deepseek_full, nc, state, q8,
                               &cmd->prompt[off], off, chunk_k, bests,
                               is_last, false)) {
            ok = false;
            break;
        }
        if (is_last) first = bests[chunk_k - 1];
        off += chunk_k;
    }

    int generated = 0;
    if (ok && first.id >= 0) {
        const int64_t pre_el = esp_timer_get_time() - chat_t0;
        const int64_t pre_io = reader->io_busy_us - pre_io0;
        const uint64_t pre_sb = reader->bytes_from_sd - pre_b0;
        const double pre_mbps = pre_io > 0 ? (double)pre_sb / (double)pre_io : 0.0;
        const FastSdStats sds = fast_sd_get_stats();
        printf("CHAT_PREFILL_DONE prompt_len=%d elapsed_s=%.3f sd_MBps=%.3f freq_hz=%" PRIu32 " crc_err=%" PRIu32 " to=%" PRIu32 "\n",
               cmd->prompt_len, pre_el / 1e6, pre_mbps, sds.freq_hz, sds.crc_errors, sds.timeouts);
        printf("CHAT_TOK step=0 pos=%d id=%d score=%.8g elapsed_s=%.3f sd_MBps=%.3f\n",
               cmd->prompt_len, first.id, first.score, pre_el / 1e6, pre_mbps);
        fflush(stdout);
        generated = 1;

        int cur_tok = first.id;
        int cur_pos = cmd->prompt_len;
        g_phase = "GEN";
        for (int step = 1; step < cmd->max_gen; ++step) {
            if (g_abort || cur_tok == EOS_ID || cur_tok == EOT_ID || cur_pos >= CONTEXT) break;
            printf("CHAT_STEP_START step=%d pos=%d in_tok=%d\n", step, cur_pos, cur_tok);
            fflush(stdout);
            const int64_t st0 = esp_timer_get_time();
            const int64_t sio0 = reader->io_busy_us;
            const uint64_t sb0 = reader->bytes_from_sd;
            Best next_b;
            if (!forward_batch_pie(reader, &deepseek_full, nc, state, q8,
                                   &cur_tok, cur_pos, 1, &next_b, true, false)) {
                break;
            }
            const int64_t sel = esp_timer_get_time() - st0;
            const int64_t sio = reader->io_busy_us - sio0;
            const uint64_t ssb = reader->bytes_from_sd - sb0;
            const double smbps = sio > 0 ? (double)ssb / (double)sio : 0.0;
            cur_tok = next_b.id;
            cur_pos++;
            generated++;
            printf("CHAT_TOK step=%d pos=%d id=%d score=%.8g elapsed_s=%.3f sd_MBps=%.3f\n",
                   step, cur_pos, cur_tok, next_b.score, sel / 1e6, smbps);
            fflush(stdout);
        }
    }

    const int64_t tot_el = esp_timer_get_time() - chat_t0;
    const FastSdStats sds_end = fast_sd_get_stats();
    printf("CHAT_DONE steps=%d total_s=%.3f aborted=%d crc_err=%" PRIu32 " to=%" PRIu32 "\n",
           generated, tot_el / 1e6, g_abort ? 1 : 0, sds_end.crc_errors, sds_end.timeouts);
    fflush(stdout);
}

static void compute_worker_task(void *arg) {
    (void)arg;
    const int64_t setup_start = esp_timer_get_time();
    esp_err_t result = fast_sd_init("0:/dseek.bin", DS_GGUF_BYTES);

    PipeReader reader;
    Q8Scratch q8;
    BatchState *state = NULL;
    NormCache *nc = NULL;
    bool pipe_ok = false, q8_ok = false;

    if (result == ESP_OK) {
        pipe_ok = pipe_init(&reader);
        q8_ok = q8_init(&q8);
        state = heap_caps_calloc(1, sizeof(BatchState), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
        nc = heap_caps_calloc(1, sizeof(NormCache), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
        if (!pipe_ok || !q8_ok || !state || !nc) result = ESP_ERR_NO_MEM;
    }

    if (result == ESP_OK) {
        const uint8_t *magic = pipe_read_sync(&reader, 0, 4);
        if (!magic || memcmp(magic, "GGUF", 4) != 0) result = ESP_ERR_INVALID_RESPONSE;
    }
    if (result == ESP_OK && !preload_norm_cache(&reader, &deepseek_full, nc)) result = ESP_FAIL;

    if (result != ESP_OK) {
        if (pipe_ok) pipe_deinit(&reader);
        if (q8_ok) q8_deinit(&q8);
        fast_sd_deinit();
        heap_caps_free(nc);
        heap_caps_free(state);
        printf("DEEPSEEK_INIT_FAIL status=%s\n", esp_err_to_name(result));
        fflush(stdout);
        vTaskDelete(NULL);
        return;
    }

    const FastSdStats sds0 = fast_sd_get_stats();
    printf("DEEPSEEK_SETUP mode=v4_1_interactive_chat elapsed_us=%" PRId64 " free_psram=%u free_int=%u\n",
           esp_timer_get_time() - setup_start,
           (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM),
           (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL));
    g_busy = false;
    g_phase = "IDLE";
    g_cur_layer = -1;
    printf("CHAT_READY max_prompt=%d max_ctx=%d freq_hz=%" PRIu32 "\n", MAX_PROMPT, CONTEXT, sds0.freq_hz);
    fflush(stdout);

    SerialCmd cmd;
    for (;;) {
        if (xQueueReceive(g_cmd_queue, &cmd, portMAX_DELAY) == pdTRUE) {
            if (cmd.type == CMD_BENCH) {
                run_bench_cmd(&reader, nc, state, &q8);
            } else if (cmd.type == CMD_CHAT) {
                run_chat_cmd(&reader, nc, state, &q8, &cmd);
            }
            g_busy = false;
            g_abort = false;
            g_phase = "IDLE";
            g_cur_layer = -1;
            const FastSdStats sds = fast_sd_get_stats();
            printf("CHAT_READY max_prompt=%d max_ctx=%d freq_hz=%" PRIu32 "\n", MAX_PROMPT, CONTEXT, sds.freq_hz);
            fflush(stdout);
        }
    }
}

void app_main(void) {
    usb_serial_jtag_driver_config_t usb_cfg = {
        .tx_buffer_size = 2048,
        .rx_buffer_size = 2048,
    };
    if (!usb_serial_jtag_is_driver_installed()) {
        usb_serial_jtag_driver_install(&usb_cfg);
    }
    usb_serial_jtag_vfs_use_driver();

    vTaskDelay(pdMS_TO_TICKS(1500));
    puts("DEEPSEEK_FAST_V4_1_BOOT (40MHz Bare-Metal GPSPI2 + 128-bit PIE SIMD + Interactive Serial Chat)");
    fflush(stdout);

    g_cmd_queue = xQueueCreate(4, sizeof(SerialCmd));
    xTaskCreatePinnedToCore(serial_rx_task, "serial_rx", 4096, NULL, 2, NULL, 0);
    xTaskCreatePinnedToCore(compute_worker_task, "ds_compute", 8192, NULL, configMAX_PRIORITIES - 4, NULL, 1);
}
