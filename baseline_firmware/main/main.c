#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "driver/usb_serial_jtag.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_rom_crc.h"
#include "esp_timer.h"
#include "esp_vfs_fat.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "sd_bench.h"

enum { DIM = 1536, FFN = 8960, HEAD = 128, HEADS = 12, KV_HEADS = 2,
       KDIM = HEAD * KV_HEADS, MAX_LAYERS = 28, CONTEXT = 8, TILE = 64 * 1024,
       ALIGN = 512, BOS = 151646 };
#ifndef DS_STEP_OUTPUTS
#define DS_STEP_OUTPUTS 2
#endif
_Static_assert(DS_STEP_OUTPUTS >= 1 && DS_STEP_OUTPUTS <= CONTEXT, "decode steps must fit the KV cache");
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
    int fd;
    uint8_t *tile;
    uint32_t length, physical_offset, last_transfer;
    uint64_t bytes;
    int64_t io_us, math_us;
} Reader;

typedef struct {
    float x[DIM], xnorm[DIM], tmp[DIM], q[DIM], norm[DIM];
    float gate[FFN], up[FFN], keys[MAX_LAYERS][CONTEXT][KDIM], values[MAX_LAYERS][CONTEXT][KDIM];
    float cos_pos[HEAD/2], sin_pos[HEAD/2];
} State;

static const char full_path[] = "/sd/dseek.bin";
#if defined(DS_PROBE_BYTES) && !defined(DS_ENABLE_USB_FULL)
static const char probe_path[] = "/sd/dsprobe.bin";
#endif

static const uint8_t *read_bytes(Reader *r, uint32_t offset, uint32_t size) {
    if (!size || offset > r->length || size > r->length - offset) return NULL;
    const uint32_t base = offset & ~(ALIGN - 1u);
    const uint32_t skip = offset - base;
    uint32_t transfer = (skip + size + ALIGN - 1u) & ~(ALIGN - 1u);
    if (transfer > r->length - base) transfer = r->length - base;
    if (transfer > TILE) return NULL;
    uint32_t carry = 0;
    if (r->last_transfer >= ALIGN && base + ALIGN == r->physical_offset && transfer >= ALIGN) {
        carry = ALIGN;
        memmove(r->tile, r->tile + r->last_transfer - ALIGN, carry);
    }
    const uint32_t needed = transfer - carry;
    const int64_t io_start = esp_timer_get_time();
    if (!carry && r->physical_offset != base && lseek(r->fd, (off_t)base, SEEK_SET) != (off_t)base)
        return NULL;
    if (needed && read(r->fd, r->tile + carry, needed) != (ssize_t)needed) return NULL;
    r->io_us += esp_timer_get_time() - io_start;
    r->physical_offset = base + transfer;
    r->last_transfer = transfer;
    r->bytes += needed;
    return r->tile + skip;
}

static float f16(const uint8_t *p) {
    const uint16_t bits = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
    const uint32_t sign = ((uint32_t)bits & 0x8000u) << 16;
    const uint32_t exponent = (bits >> 10) & 31u;
    const uint32_t fraction = bits & 1023u;
    if (exponent == 0) return ldexpf(sign ? -(float)fraction : (float)fraction, -24);
    const uint32_t expanded = sign | ((exponent == 31 ? 255u : exponent + 112u) << 23) | (fraction << 13);
    float result;
    memcpy(&result, &expanded, sizeof(result));
    return result;
}

static void q4_row(const uint8_t *packed, float *row, int cols) {
    for (int col = 0; col < cols; col += 32, packed += 18) {
        const float scale = f16(packed);
        for (int j = 0; j < 16; ++j) {
            const unsigned q = packed[2 + j];
            row[col + j] = scale * ((int)(q & 15u) - 8);
            row[col + 16 + j] = scale * ((int)(q >> 4) - 8);
        }
    }
}

static float dot_q4(const uint8_t *packed, const float *x, int cols) {
    float sum = 0;
    for (int col = 0; col < cols; col += 32, packed += 18, x += 32) {
        float partial = 0;
        for (int j = 0; j < 16; ++j) {
            const unsigned q = packed[2 + j];
            partial += ((int)(q & 15u) - 8) * x[j] + ((int)(q >> 4) - 8) * x[16 + j];
        }
        sum += partial * f16(packed);
    }
    return sum;
}

static float dot_q6(const uint8_t *packed, const float *x, int cols) {
    float sum = 0;
    for (int col = 0; col < cols; col += 256, packed += 210, x += 256) {
        const float scale = f16(packed + 208);
        float block = 0;
        for (int half = 0; half < 2; ++half) {
            const uint8_t *lo = packed + 64*half;
            const uint8_t *hi = packed + 128 + 32*half;
            const int8_t *sc = (const int8_t *)(packed + 192 + 8*half);
            const float *a = x + 128*half;
            for (int group = 0; group < 4; ++group) {
                const int offset = group % 2 * 32;
                const int shift = group / 2 * 4;
                for (int chunk = 0; chunk < 2; ++chunk) {
                    float partial = 0;
                    for (int j = 16*chunk; j < 16*(chunk+1); ++j) {
                        const int q = ((lo[offset+j] >> shift) & 15u) + (((hi[j] >> (2*group)) & 3u) << 4);
                        partial += (q - 32) * a[32*group+j];
                    }
                    block += sc[2*group+chunk] * partial;
                }
            }
        }
        sum += scale * block;
    }
    return sum;
}

typedef struct {
    int id;
    float score;
} Best;

static bool project(Reader *r, Tensor w, const float *x, float *out, Best *best) {
    if (w.type != Q4_0 && w.type != Q6_K) return false;
    const int rows_tile = (TILE - 2 * ALIGN) / w.stride;
    for (int first = 0; first < (int)w.rows; first += rows_tile) {
        const int remaining = w.rows - first;
        const int count = remaining < rows_tile ? remaining : rows_tile;
        const uint8_t *packed = read_bytes(r, w.offset + first*w.stride, count*w.stride);
        if (!packed) return false;
        const int64_t math_start = esp_timer_get_time();
        for (int i = 0; i < count; ++i, packed += w.stride) {
            const float score = w.type == Q4_0 ? dot_q4(packed, x, w.cols) : dot_q6(packed, x, w.cols);
            if (out) out[first+i] = score;
            else if (score > best->score) *best = (Best){first+i, score};
        }
        r->math_us += esp_timer_get_time() - math_start;
        if (first % (rows_tile*16) == 0) vTaskDelay(1);
    }
    return true;
}

static bool vector(Reader *r, Tensor w, float *out, bool add) {
    if (w.type != F32 || w.rows != 1) return false;
    const uint8_t *packed = read_bytes(r, w.offset, w.stride);
    if (!packed) return false;
    const int64_t math_start = esp_timer_get_time();
    if (!add) memcpy(out, packed, w.stride);
    else {
        for (unsigned i = 0; i < w.cols; ++i) {
            float bias;
            memcpy(&bias, packed + 4*i, sizeof(bias));
            out[i] += bias;
        }
    }
    r->math_us += esp_timer_get_time() - math_start;
    return true;
}

static bool normalize(Reader *r, Tensor w, State *s) {
    if (!vector(r, w, s->norm, false)) return false;
    const int64_t math_start = esp_timer_get_time();
    float squared = 0;
    for (int i = 0; i < DIM; ++i) squared += s->x[i] * s->x[i];
    const float scale = 1.0f / sqrtf(squared / DIM + 1e-6f);
    for (int i = 0; i < DIM; ++i) s->xnorm[i] = s->x[i] * s->norm[i] * scale;
    r->math_us += esp_timer_get_time() - math_start;
    return true;
}

static void rotate(float *x, const State *s, int heads) {
    for (int head = 0; head < heads; ++head, x += HEAD) {
        for (int i = 0; i < HEAD/2; ++i) {
            const float a = x[i], b = x[i+HEAD/2];
            x[i] = a * s->cos_pos[i] - b * s->sin_pos[i];
            x[i+HEAD/2] = b * s->cos_pos[i] + a * s->sin_pos[i];
        }
    }
}

static void attend(State *s, int layer, int pos) {
    rotate(s->q, s, HEADS);
    rotate(s->keys[layer][pos], s, KV_HEADS);
    for (int h = 0; h < HEADS; ++h) {
        const int khead = h / (HEADS / KV_HEADS);
        const float *q = s->q + h*HEAD;
        float *out = s->xnorm + h*HEAD;
        float scores[CONTEXT];
        float best = -INFINITY;
        for (int step = 0; step <= pos; ++step) {
            const float *k = s->keys[layer][step] + khead*HEAD;
            float score = 0;
            for (int i = 0; i < HEAD; ++i) score += q[i] * k[i];
            scores[step] = score * (1.0f / sqrtf(HEAD));
            if (scores[step] > best) best = scores[step];
        }
        float sum = 0;
        for (int step = 0; step <= pos; ++step) {
            scores[step] = expf(scores[step] - best);
            sum += scores[step];
        }
        memset(out, 0, HEAD*sizeof(float));
        for (int step = 0; step <= pos; ++step) {
            const float *v = s->values[layer][step] + khead*HEAD;
            const float weight = scores[step]/sum;
            for (int i = 0; i < HEAD; ++i) out[i] += weight * v[i];
        }
    }
}

static bool forward(Reader *r, const Model *m, State *s, int token, int pos, bool probe, Best *best) {
    const Tensor emb = m->embedding;
    if (token < 0 || token >= (int)emb.rows || emb.type != Q4_0 || pos < 0 || pos >= CONTEXT) return false;
    const uint8_t *packed = read_bytes(r, emb.offset + token*emb.stride, emb.stride);
    if (!packed) return false;
    int64_t math_start = esp_timer_get_time();
    q4_row(packed, s->x, DIM);
    for (int i = 0; i < HEAD/2; ++i) {
        const float angle = pos * powf(10000.0f, -2.0f*i/HEAD);
        s->cos_pos[i] = cosf(angle);
        s->sin_pos[i] = sinf(angle);
    }
    r->math_us += esp_timer_get_time() - math_start;

    for (int i = 0; i < m->layer_count; ++i) {
        const int64_t time = esp_timer_get_time();
        const Layer *l = &m->layers[i];
        float *k = s->keys[i][pos], *v = s->values[i][pos];
        if (!normalize(r, l->norm, s) ||
            !project(r, l->q, s->xnorm, s->q, NULL) || !vector(r, l->qb, s->q, true) ||
            !project(r, l->k, s->xnorm, k, NULL) || !vector(r, l->kb, k, true) ||
            !project(r, l->v, s->xnorm, v, NULL) || !vector(r, l->vb, v, true)) return false;
        math_start = esp_timer_get_time();
        attend(s, i, pos);
        r->math_us += esp_timer_get_time() - math_start;
        if (!project(r, l->o, s->xnorm, s->tmp, NULL)) return false;
        math_start = esp_timer_get_time();
        for (int j = 0; j < DIM; ++j) s->x[j] += s->tmp[j];
        r->math_us += esp_timer_get_time() - math_start;

        if (!normalize(r, l->ffn_norm, s) ||
            !project(r, l->gate, s->xnorm, s->gate, NULL) ||
            !project(r, l->up, s->xnorm, s->up, NULL)) return false;
        math_start = esp_timer_get_time();
        for (int j = 0; j < FFN; ++j) s->gate[j] *= s->up[j] / (1.0f + expf(-s->gate[j]));
        r->math_us += esp_timer_get_time() - math_start;
        if (!project(r, l->down, s->gate, s->tmp, NULL)) return false;
        math_start = esp_timer_get_time();
        for (int j = 0; j < DIM; ++j) s->x[j] += s->tmp[j];
        r->math_us += esp_timer_get_time() - math_start;
        printf("DEEPSEEK_LAYER pos=%d layer=%d first=%.8g sample17=%.8g sample777=%.8g last=%.8g read_bytes=%" PRIu64 " elapsed_ms=%.1f\n",
               pos, i, s->x[0], s->x[17], s->x[777], s->x[DIM-1], r->bytes,
               (esp_timer_get_time() - time) / 1000.0);
        fflush(stdout);
    }
    *best = (Best){-1, -INFINITY};
    if (!normalize(r, m->final_norm, s) || !project(r, m->output, s->xnorm, NULL, best)) return false;
    if (probe) printf("DEEPSEEK_PROBE_HEAD rows=%" PRIu32 "\n", m->output.rows);
    return best->id >= 0 && isfinite(best->score);
}

#if defined(DS_PROBE_BYTES) || defined(DS_ENABLE_USB_FULL)
static bool send_upload_command(const char *command, int size) {
    const TickType_t deadline = pdMS_TO_TICKS(5000);
    return size > 0 && size < 80 &&
           usb_serial_jtag_write_bytes(command, size, deadline) == size &&
           usb_serial_jtag_wait_tx_done(deadline) == ESP_OK;
}

static esp_err_t receive_file(const char *path, const char *temp, size_t length,
                              uint32_t expected_crc, uint8_t *buffer) {

    const int target = open(temp, O_RDWR | O_CREAT, 0666);
    if (target < 0) return ESP_FAIL;
    const off_t partial = lseek(target, 0, SEEK_END);
    if (partial < 0 || (uint64_t)partial > length || lseek(target, 0, SEEK_SET) != 0) {
        close(target);
        return ESP_ERR_INVALID_SIZE;
    }
    uint64_t free_bytes = 0;
    esp_err_t result = esp_vfs_fat_info("/sd", NULL, &free_bytes);
    if (result != ESP_OK || free_bytes < length - (size_t)partial) {
        printf("DEEPSEEK_SD space_required=%u space_free=%" PRIu64 "\n",
               (unsigned)(length - (size_t)partial), free_bytes);
        close(target);
        return result != ESP_OK ? result : ESP_ERR_INVALID_SIZE;
    }
    uint32_t crc = 0;
    for (size_t at = 0; at < (size_t)partial;) {
        const size_t remain = (size_t)partial - at;
        const size_t size = remain < TILE ? remain : TILE;
        if (read(target, buffer, size) != (ssize_t)size) {
            close(target);
            return ESP_FAIL;
        }
        crc = esp_rom_crc32_le(crc, buffer, size);
        at += size;
        if ((at / TILE) % 64 == 0) vTaskDelay(1);
    }
    usb_serial_jtag_driver_config_t usb = {.tx_buffer_size = 1024, .rx_buffer_size = 46 * 1024};
    result = usb_serial_jtag_driver_install(&usb);
    if (result != ESP_OK) {
        close(target);
        return result;
    }
    char command[80];
    int command_length = snprintf(command, sizeof(command), "WEIGHT_RESUME %u %08" PRIx32 "\n",
                                  (unsigned)partial, crc);
    if (!send_upload_command(command, command_length)) result = ESP_ERR_TIMEOUT;
    size_t offset = (size_t)partial;
    for (; offset < length && result == ESP_OK;) {
        const size_t available = length - offset;
        const size_t size = available < 32768 ? available : 32768;
        command_length = snprintf(command, sizeof(command), "WEIGHT_REQUEST %u %u\n",
                                  (unsigned)offset, (unsigned)size);
        if (!send_upload_command(command, command_length)) {
            printf("DEEPSEEK_USB timeout sending offset=%u\n", (unsigned)offset);
            result = ESP_ERR_TIMEOUT;
            break;
        }
        for (size_t filled = 0; filled < size;) {
            const int got = usb_serial_jtag_read_bytes(buffer + filled, size - filled, pdMS_TO_TICKS(25000));
            if (got <= 0) {
                result = ESP_ERR_TIMEOUT;
                printf("DEEPSEEK_USB timeout offset=%u filled=%u\n", (unsigned)offset, (unsigned)filled);
                break;
            }
            filled += got;
        }
        if (result != ESP_OK) break;
        if (write(target, buffer, size) != (ssize_t)size) {
            result = ESP_FAIL;
            if (ftruncate(target, offset) != 0) result = ESP_ERR_INVALID_STATE;
            break;
        }
        crc = esp_rom_crc32_le(crc, buffer, size);
        offset += size;
        if ((offset & ((16u << 20) - 1u)) == 0 && fsync(target) != 0) result = ESP_FAIL;
    }
    usb_serial_jtag_driver_uninstall();
    if (close(target) != 0) result = ESP_FAIL;
    if (result == ESP_OK && crc != expected_crc) result = ESP_ERR_INVALID_CRC;
    if (result == ESP_OK && rename(temp, path) != 0) result = ESP_FAIL;
    if (result == ESP_ERR_INVALID_CRC) unlink(temp);
    printf("DEEPSEEK_UPLOAD crc=%08" PRIx32 " status=%s\n", crc, esp_err_to_name(result));
    return result;
}
#endif

static esp_err_t run(State *state, Reader *reader, int64_t setup_start) {
    const Model *model = &deepseek_full;
    esp_err_t result = er_sd_mount();
    if (result != ESP_OK) return result;
    const char *mode = "full";
    reader->length = DS_GGUF_BYTES;
    reader->fd = open(full_path, O_RDONLY);
#if defined(DS_ENABLE_USB_FULL)
    if (reader->fd < 0 && errno == ENOENT) {
        result = receive_file(full_path, "/sd/dseek.tmp", DS_GGUF_BYTES, DS_GGUF_CRC, reader->tile);
        if (result != ESP_OK) return result;
        reader->fd = open(full_path, O_RDONLY);
    }
#elif defined(DS_PROBE_BYTES)
    if (reader->fd < 0 && errno == ENOENT) {
        mode = "probe";
        model = &deepseek_probe;
        reader->length = DS_PROBE_BYTES;
        reader->fd = open(probe_path, O_RDONLY);
        if (reader->fd < 0 && errno == ENOENT) {
            result = receive_file(probe_path, "/sd/dsprobe.tmp", DS_PROBE_BYTES, DS_PROBE_CRC, reader->tile);
            if (result != ESP_OK) return result;
            reader->fd = open(probe_path, O_RDONLY);
        }
    }
#endif
    if (reader->fd < 0) {
        puts("DEEPSEEK_SD missing /sd/dseek.bin");
        return ESP_ERR_NOT_FOUND;
    }
    if (lseek(reader->fd, 0, SEEK_END) != (off_t)reader->length ||
        lseek(reader->fd, 0, SEEK_SET) != 0) return ESP_ERR_INVALID_SIZE;
    if (model == &deepseek_full) {
        const uint8_t *magic = read_bytes(reader, 0, 4);
        if (!magic || memcmp(magic, "GGUF", 4) != 0) return ESP_ERR_INVALID_RESPONSE;
    }
    const int64_t setup_us = esp_timer_get_time() - setup_start;
    const bool probe = model != &deepseek_full;
    printf("DEEPSEEK_SETUP mode=%s elapsed_us=%" PRId64 " model_read_bytes=%" PRIu64 "\n",
           mode, setup_us, reader->bytes);
    printf("DEEPSEEK_LOAD mode=%s layers=%d context=%d file_bytes=%" PRIu32 " state_bytes=%u free_psram=%u\n",
           mode, model->layer_count, CONTEXT, reader->length, (unsigned)sizeof(*state),
           (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
    int token = probe ? 0 : BOS;
    for (int pos = 0; pos < (probe ? 2 : DS_STEP_OUTPUTS); ++pos) {
        const int64_t start = esp_timer_get_time();
        const int64_t io_start = reader->io_us;
        const int64_t math_start = reader->math_us;
        const uint64_t bytes_start = reader->bytes;
        Best best;
        const int input = probe ? pos : token;
        printf("DEEPSEEK_STEP mode=%s pos=%d input_id=%d\n", mode, pos, input);
        if (!forward(reader, model, state, input, pos, probe, &best)) return ESP_FAIL;
        const int64_t elapsed = esp_timer_get_time() - start;
        const int64_t io = reader->io_us - io_start;
        const int64_t math = reader->math_us - math_start;
        printf("DEEPSEEK_TOKEN mode=%s pos=%d id=%d score=%.8g elapsed_ms=%.1f\n",
               mode, pos, best.id, best.score, elapsed / 1000.0);
        printf("DEEPSEEK_TIMING pos=%d total_us=%" PRId64 " sd_us=%" PRId64
               " math_us=%" PRId64 " other_us=%" PRId64 " read_bytes=%" PRIu64 "\n",
               pos, elapsed, io, math, elapsed - io - math, reader->bytes - bytes_start);
        if (!probe) token = best.id;
    }
    printf("DEEPSEEK_DONE mode=%s read_bytes=%" PRIu64 "\n", mode, reader->bytes);
    return ESP_OK;
}

void app_main(void) {
    vTaskDelay(pdMS_TO_TICKS(5000));
    const int64_t setup_start = esp_timer_get_time();
    Reader reader = {.fd = -1};
    reader.tile = heap_caps_malloc(TILE, MALLOC_CAP_INTERNAL | MALLOC_CAP_DMA);
    State *state = heap_caps_calloc(1, sizeof(State), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    const esp_err_t result = reader.tile && state ? run(state, &reader, setup_start) : ESP_ERR_NO_MEM;
    if (reader.fd >= 0) close(reader.fd);
    free(reader.tile);
    free(state);
    ESP_LOGI("DeepSeek", "DEEPSEEK_STATUS %s", esp_err_to_name(result));
    ESP_LOGI("DeepSeek", "TEST_DONE");
}




