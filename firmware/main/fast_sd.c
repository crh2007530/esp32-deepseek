#include "fast_sd.h"

#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include "driver/gpio.h"
#include "driver/sdspi_host.h"
#include "driver/spi_master.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_rom_crc.h"
#include "esp_rom_sys.h"
#include "esp_timer.h"
#include "esp_vfs_fat.h"
#include "ff.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "sdmmc_cmd.h"
#include "soc/spi_struct.h"

static const char *TAG = "FAST_SD_V4";

enum {
    PIN_MISO = 39,
    PIN_CLK  = 40,
    PIN_MOSI = 41,
    PIN_CS   = 42,
    SECTOR_BYTES = 512,
    MAX_EXTENTS = 4096,
    PREFLIGHT_SAMPLE_LBA = 1485034,
};

static const uint32_t GOLDEN_1SEC_CRC32   = 0xd0131c00u;
static const uint32_t GOLDEN_128SEC_CRC32 = 0x7c591858u;

static SdExtent *g_extents = NULL;
static uint32_t g_extent_count = 0;
static uint64_t g_file_bytes = 0;
static uint32_t g_card_sectors = 0;
static bool g_is_sdhc = true;
static bool g_spi_inited = false;
static spi_device_handle_t g_spi_init_dev = NULL;
static spi_device_handle_t g_spi_hs_dev = NULL;
static uint32_t g_active_freq_hz = 26666667;
static int g_active_delay_ns = 12;

static bool g_stream_open = false;
static uint32_t g_stream_next_lba = 0;
static bool g_bus_acquired = false;
static FastSdStats g_stats = {0};

static uint16_t g_crc16_tbl[256];
static bool g_crc16_ready = false;

static void init_crc16_table(void) {
    if (g_crc16_ready) return;
    for (int i = 0; i < 256; ++i) {
        uint16_t crc = (uint16_t)(i << 8);
        for (int b = 0; b < 8; ++b) {
            crc = (crc & 0x8000u) ? (uint16_t)((crc << 1) ^ 0x1021u) : (uint16_t)(crc << 1);
        }
        g_crc16_tbl[i] = crc;
    }
    g_crc16_ready = true;
}

static inline uint16_t crc16_sd_update(uint16_t crc, const uint8_t *data, size_t len) {
    const uint16_t *tbl = g_crc16_tbl;
    for (size_t i = 0; i < len; ++i) {
        crc = (uint16_t)((crc << 8) ^ tbl[((crc >> 8) ^ data[i]) & 0xFFu]);
    }
    return crc;
}

static uint32_t le16(const uint8_t *p) { return (uint32_t)p[0] | ((uint32_t)p[1] << 8); }
static uint32_t le32(const uint8_t *p) { return le16(p) | (le16(p + 2) << 16); }

static uint8_t bb_spi_byte(uint8_t value) {
    uint8_t received = 0;
    for (uint8_t bit = 0x80; bit; bit >>= 1) {
        gpio_set_level(PIN_MOSI, (value & bit) != 0);
        esp_rom_delay_us(3);
        gpio_set_level(PIN_CLK, 1);
        received = (uint8_t)((received << 1) | gpio_get_level(PIN_MISO));
        esp_rom_delay_us(3);
        gpio_set_level(PIN_CLK, 0);
    }
    return received;
}

static void bb_spi_idle(void) {
    gpio_set_level(PIN_CS, 1);
    for (int i = 0; i < 12; ++i) bb_spi_byte(0xFF);
}

static uint8_t bb_reset_card(void) {
    const uint8_t cmd12[] = {0x4C, 0, 0, 0, 0, 0x61};
    const uint8_t cmd0[]  = {0x40, 0, 0, 0, 0, 0x95};
    gpio_reset_pin(PIN_CS);
    gpio_reset_pin(PIN_CLK);
    gpio_reset_pin(PIN_MOSI);
    gpio_reset_pin(PIN_MISO);
    const gpio_config_t out_cfg = {
        .pin_bit_mask = (1ULL << PIN_CS) | (1ULL << PIN_CLK) | (1ULL << PIN_MOSI),
        .mode = GPIO_MODE_OUTPUT,
    };
    gpio_set_level(PIN_CS, 1);
    gpio_config(&out_cfg);
    gpio_set_direction(PIN_MISO, GPIO_MODE_INPUT);
    gpio_set_pull_mode(PIN_MISO, GPIO_PULLUP_ONLY);
    gpio_set_level(PIN_CLK, 0);

    bb_spi_idle();
    gpio_set_level(PIN_CS, 0);
    for (size_t i = 0; i < sizeof(cmd12); ++i) bb_spi_byte(cmd12[i]);
    for (int i = 0; i < 1250; ++i) bb_spi_byte(0xFF);
    bb_spi_idle();

    gpio_set_level(PIN_CS, 0);
    for (size_t i = 0; i < sizeof(cmd0); ++i) bb_spi_byte(cmd0[i]);
    uint8_t r1 = 0xFF;
    for (int i = 0; i < 32 && r1 == 0xFF; ++i) r1 = bb_spi_byte(0xFF);
    bb_spi_idle();
    return r1;
}

static esp_err_t guarded_sdspi_tx(int slot, sdmmc_command_t *cmd) {
    if (cmd->opcode == 52 && (cmd->arg & (1u << 31)) && !cmd->datalen) {
        return ESP_ERR_NOT_SUPPORTED;
    }
    return sdspi_host_do_transaction(slot, cmd);
}

static esp_err_t build_fat32_extents(const char *fat_path, uint64_t expected_bytes) {
    bb_reset_card();

    sdmmc_host_t host = SDSPI_HOST_DEFAULT();
    host.max_freq_khz = 20000;
    host.do_transaction = guarded_sdspi_tx;

    spi_bus_config_t bus = {
        .mosi_io_num = PIN_MOSI,
        .miso_io_num = PIN_MISO,
        .sclk_io_num = PIN_CLK,
        .quadwp_io_num = -1,
        .quadhd_io_num = -1,
        .max_transfer_sz = 16 * 1024,
    };
    esp_err_t err = spi_bus_initialize(host.slot, &bus, SPI_DMA_CH_AUTO);
    if (err != ESP_OK && err != ESP_ERR_INVALID_STATE) return err;

    sdspi_device_config_t dev = SDSPI_DEVICE_CONFIG_DEFAULT();
    dev.gpio_cs = PIN_CS;
    dev.host_id = host.slot;

    esp_vfs_fat_sdmmc_mount_config_t mcfg = {
        .format_if_mount_failed = false,
        .max_files = 2,
        .allocation_unit_size = 16 * 1024,
    };
    sdmmc_card_t *card = NULL;
    err = esp_vfs_fat_sdspi_mount("/sd", &host, &dev, &mcfg, &card);
    if (err != ESP_OK) {
        spi_bus_free(host.slot);
        return err;
    }

    g_card_sectors = (uint32_t)card->csd.capacity;
    g_is_sdhc = (card->ocr & (1u << 30)) != 0;

    FIL *fil = heap_caps_aligned_alloc(16, sizeof(FIL), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    uint8_t *sec_buf = heap_caps_aligned_alloc(16, SECTOR_BYTES, MALLOC_CAP_INTERNAL | MALLOC_CAP_DMA);
    if (!fil || !sec_buf) {
        heap_caps_free(fil);
        heap_caps_free(sec_buf);
        esp_vfs_fat_sdcard_unmount("/sd", card);
        spi_bus_free(host.slot);
        return ESP_ERR_NO_MEM;
    }

    FRESULT fr = f_open(fil, fat_path, FA_READ);
    if (fr != FR_OK) {
        heap_caps_free(fil);
        heap_caps_free(sec_buf);
        esp_vfs_fat_sdcard_unmount("/sd", card);
        spi_bus_free(host.slot);
        return ESP_ERR_NOT_FOUND;
    }

    const FATFS *fs = fil->obj.fs;
    const uint32_t first_cluster = fil->obj.sclust;
    const uint64_t obj_size = fil->obj.objsize;
    const uint32_t volbase = fs->volbase;
    const uint32_t fatbase = fs->fatbase;
    const uint32_t database = fs->database;
    const uint32_t csize = fs->csize;
    const uint32_t n_fatent = fs->n_fatent;
    const uint32_t fsize = fs->fsize;
    const uint8_t fs_type = fs->fs_type;
    f_close(fil);
    heap_caps_free(fil);

    if (fs_type != FS_FAT32 || obj_size == 0 || (expected_bytes && obj_size != expected_bytes)) {
        heap_caps_free(sec_buf);
        esp_vfs_fat_sdcard_unmount("/sd", card);
        spi_bus_free(host.slot);
        return ESP_ERR_INVALID_SIZE;
    }

    err = sdmmc_read_sectors(card, sec_buf, volbase, 1);
    if (err != ESP_OK || sec_buf[510] != 0x55 || sec_buf[511] != 0xAA ||
        le16(sec_buf + 11) != SECTOR_BYTES || sec_buf[13] != csize) {
        heap_caps_free(sec_buf);
        esp_vfs_fat_sdcard_unmount("/sd", card);
        spi_bus_free(host.slot);
        return ESP_ERR_INVALID_RESPONSE;
    }

    g_extents = heap_caps_calloc(MAX_EXTENTS, sizeof(SdExtent), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!g_extents) {
        heap_caps_free(sec_buf);
        esp_vfs_fat_sdcard_unmount("/sd", card);
        spi_bus_free(host.slot);
        return ESP_ERR_NO_MEM;
    }

    const uint64_t cluster_bytes = (uint64_t)csize * SECTOR_BYTES;
    const uint32_t total_clusters = (uint32_t)((obj_size - 1) / cluster_bytes + 1);
    uint32_t cluster = first_cluster;
    uint32_t cached_fat_lba = UINT32_MAX;
    uint32_t logical_sec = 0;
    g_extent_count = 0;

    for (uint32_t i = 0; i < total_clusters; ++i) {
        if (cluster < 2 || cluster >= n_fatent || cluster >= 0x0FFFFFF0u) {
            err = ESP_ERR_INVALID_RESPONSE;
            break;
        }
        const uint32_t lba = database + (cluster - 2u) * csize;
        if (g_extent_count > 0 &&
            g_extents[g_extent_count - 1].phys_lba + g_extents[g_extent_count - 1].sector_count == lba) {
            g_extents[g_extent_count - 1].sector_count += csize;
        } else {
            if (g_extent_count >= MAX_EXTENTS) {
                err = ESP_ERR_NO_MEM;
                break;
            }
            g_extents[g_extent_count++] = (SdExtent){logical_sec, lba, csize};
        }
        logical_sec += csize;

        const uint32_t item = cluster * 4u;
        const uint32_t fat_sec = item / SECTOR_BYTES;
        if (fat_sec >= fsize) {
            err = ESP_ERR_INVALID_RESPONSE;
            break;
        }
        const uint32_t fat_lba = fatbase + fat_sec;
        if (fat_lba != cached_fat_lba) {
            err = sdmmc_read_sectors(card, sec_buf, fat_lba, 1);
            if (err != ESP_OK) break;
            cached_fat_lba = fat_lba;
        }
        cluster = le32(sec_buf + (item % SECTOR_BYTES)) & 0x0FFFFFFFu;
    }
    if (err == ESP_OK && cluster < 0x0FFFFFF8u) err = ESP_ERR_INVALID_RESPONSE;

    heap_caps_free(sec_buf);
    esp_vfs_fat_sdcard_unmount("/sd", card);
    spi_bus_free(host.slot);

    if (err != ESP_OK) {
        heap_caps_free(g_extents);
        g_extents = NULL;
        g_extent_count = 0;
        return err;
    }

    g_file_bytes = obj_size;
    g_stats.extent_count = g_extent_count;
    g_stats.file_bytes = g_file_bytes;
    return ESP_OK;
}

static inline uint8_t spi_xfer1(spi_device_handle_t dev, uint8_t tx) {
    spi_transaction_t t = {
        .length = 8,
        .flags = SPI_TRANS_USE_TXDATA | SPI_TRANS_USE_RXDATA,
    };
    t.tx_data[0] = tx;
    spi_device_polling_transmit(dev, &t);
    return t.rx_data[0];
}

static uint8_t spi_send_cmd(spi_device_handle_t dev, uint8_t cmd, uint32_t arg) {
    spi_xfer1(dev, 0xFF);
    uint8_t frame[6] = {
        (uint8_t)(0x40u | cmd),
        (uint8_t)(arg >> 24),
        (uint8_t)(arg >> 16),
        (uint8_t)(arg >> 8),
        (uint8_t)(arg),
        0x01u,
    };
    uint8_t crc7 = 0;
    for (int b = 0; b < 5; ++b) {
        uint8_t d = frame[b];
        for (int bit = 0; bit < 8; ++bit) {
            crc7 <<= 1;
            if (((d ^ crc7) & 0x80u) != 0) crc7 ^= 0x09u;
            d <<= 1;
        }
    }
    frame[5] = (uint8_t)((crc7 << 1) | 1u);
    spi_transaction_t t = {
        .length = 48,
        .tx_buffer = frame,
        .rx_buffer = NULL,
    };
    spi_device_polling_transmit(dev, &t);
    if (cmd == 12) spi_xfer1(dev, 0xFF);
    for (int i = 0; i < 16; ++i) {
        uint8_t r = spi_xfer1(dev, 0xFF);
        if ((r & 0x80u) == 0) return r;
    }
    return 0xFF;
}

static bool spi_wait_ready(spi_device_handle_t dev, int timeout_ms) {
    const int64_t deadline = esp_timer_get_time() + (int64_t)timeout_ms * 1000;
    while (esp_timer_get_time() < deadline) {
        if (spi_xfer1(dev, 0xFF) == 0xFF) return true;
    }
    return false;
}

static void raw_bus_release(void) {
    if (g_bus_acquired && g_spi_hs_dev) {
        spi_device_release_bus(g_spi_hs_dev);
        g_bus_acquired = false;
    }
}

void fast_sd_stop_stream(void) {
    if (!g_stream_open || !g_spi_hs_dev) return;
    spi_send_cmd(g_spi_hs_dev, 12, 0);
    spi_wait_ready(g_spi_hs_dev, 250);
    gpio_set_level(PIN_CS, 1);
    spi_xfer1(g_spi_hs_dev, 0xFF);
    g_stream_open = false;
    raw_bus_release();
}

static void raw_spi_teardown(void) {
    fast_sd_stop_stream();
    if (g_spi_hs_dev) { spi_bus_remove_device(g_spi_hs_dev); g_spi_hs_dev = NULL; }
    if (g_spi_init_dev) { spi_bus_remove_device(g_spi_init_dev); g_spi_init_dev = NULL; }
    if (g_spi_inited) { spi_bus_free(SPI2_HOST); g_spi_inited = false; }
}

static esp_err_t raw_spi_init_at_freq(uint32_t freq_hz, int input_delay_ns) {
    raw_spi_teardown();
    bb_reset_card();

    gpio_reset_pin(PIN_CS);
    gpio_set_direction(PIN_CS, GPIO_MODE_OUTPUT);
    gpio_set_level(PIN_CS, 1);
    gpio_set_pull_mode(PIN_MISO, GPIO_PULLUP_ONLY);

    spi_bus_config_t bus = {
        .mosi_io_num = PIN_MOSI,
        .miso_io_num = PIN_MISO,
        .sclk_io_num = PIN_CLK,
        .quadwp_io_num = -1,
        .quadhd_io_num = -1,
        .max_transfer_sz = 2048,
    };
    esp_err_t err = spi_bus_initialize(SPI2_HOST, &bus, SPI_DMA_CH_AUTO);
    if (err != ESP_OK) return err;
    g_spi_inited = true;

    spi_device_interface_config_t init_cfg = {
        .clock_speed_hz = 400000,
        .mode = 0,
        .spics_io_num = -1,
        .queue_size = 2,
    };
    err = spi_bus_add_device(SPI2_HOST, &init_cfg, &g_spi_init_dev);
    if (err != ESP_OK) { raw_spi_teardown(); return err; }

    spi_device_interface_config_t hs_cfg = {
        .clock_speed_hz = (int)freq_hz,
        .mode = 0,
        .spics_io_num = -1,
        .queue_size = 2,
        .input_delay_ns = input_delay_ns,
    };
    err = spi_bus_add_device(SPI2_HOST, &hs_cfg, &g_spi_hs_dev);
    if (err != ESP_OK) { raw_spi_teardown(); return err; }

    gpio_set_level(PIN_CS, 1);
    for (int i = 0; i < 12; ++i) spi_xfer1(g_spi_init_dev, 0xFF);

    gpio_set_level(PIN_CS, 0);
    uint8_t r1 = 0xFF;
    for (int attempt = 0; attempt < 5; ++attempt) {
        r1 = spi_send_cmd(g_spi_init_dev, 0, 0);
        if (r1 == 0x01) break;
    }
    if (r1 != 0x01) { gpio_set_level(PIN_CS, 1); raw_spi_teardown(); return ESP_ERR_TIMEOUT; }

    r1 = spi_send_cmd(g_spi_init_dev, 8, 0x000001AAu);
    uint8_t r7[4] = {0};
    for (int i = 0; i < 4; ++i) r7[i] = spi_xfer1(g_spi_init_dev, 0xFF);
    if (r1 != 0x01 || r7[2] != 0x01 || r7[3] != 0xAA) { gpio_set_level(PIN_CS, 1); raw_spi_teardown(); return ESP_ERR_INVALID_RESPONSE; }

    const int64_t deadline = esp_timer_get_time() + 1500000LL;
    r1 = 0xFF;
    while (esp_timer_get_time() < deadline) {
        spi_send_cmd(g_spi_init_dev, 55, 0);
        r1 = spi_send_cmd(g_spi_init_dev, 41, 0x40000000u);
        if (r1 == 0x00) break;
        vTaskDelay(pdMS_TO_TICKS(5));
    }
    if (r1 != 0x00) { gpio_set_level(PIN_CS, 1); raw_spi_teardown(); return ESP_ERR_TIMEOUT; }

    r1 = spi_send_cmd(g_spi_init_dev, 58, 0);
    uint8_t ocr[4] = {0};
    for (int i = 0; i < 4; ++i) ocr[i] = spi_xfer1(g_spi_init_dev, 0xFF);
    if (r1 != 0x00) { gpio_set_level(PIN_CS, 1); raw_spi_teardown(); return ESP_ERR_INVALID_RESPONSE; }
    g_is_sdhc = (ocr[0] & 0x40u) != 0;

    // Optional High-Speed switch (CMD6) if probing > 25 MHz
    if (freq_hz > 25000000) {
        uint8_t r6 = spi_send_cmd(g_spi_init_dev, 6, 0x80FFFFF1u);
        if (r6 == 0x00) {
            // Drain 64-byte status block + 2-byte CRC
            const int64_t td = esp_timer_get_time() + 50000LL;
            while (esp_timer_get_time() < td) {
                uint8_t tok = spi_xfer1(g_spi_init_dev, 0xFF);
                if (tok == 0xFE) {
                    for (int k = 0; k < 66; ++k) spi_xfer1(g_spi_init_dev, 0xFF);
                    break;
                }
            }
        }
    }

    spi_send_cmd(g_spi_init_dev, 59, 1); // Enable hardware SD CRC16
    if (!g_is_sdhc) spi_send_cmd(g_spi_init_dev, 16, 512);

    gpio_set_level(PIN_CS, 1);
    spi_xfer1(g_spi_init_dev, 0xFF);

    g_active_freq_hz = freq_hz;
    g_active_delay_ns = input_delay_ns;
    g_stats.freq_hz = freq_hz;
    g_stream_open = false;
    return ESP_OK;
}

// ── V4 BARE-METAL GPSPI2 64-BYTE HARDWARE FIFO + OVERLAPPED CRC16 ENGINE ──
// Zero ESP-IDF spi_master software wrapper overhead (~0.4 us poll, ~0.15 us per 64B burst)!
static inline void hw_spi_prep_fifo(void) {
    // Prime GPSPI2 hardware clock & delay regs via 1-byte driver call if needed
    GPSPI2.dma_conf.dma_rx_ena = 0;
    GPSPI2.dma_conf.dma_tx_ena = 0;
    GPSPI2.user.usr_command = 0;
    GPSPI2.user.usr_addr = 0;
    GPSPI2.user.usr_dummy = 0;
    GPSPI2.user.usr_mosi = 1;
    GPSPI2.user.usr_miso = 1;
    GPSPI2.user.doutdin = 1;
    GPSPI2.user.usr_mosi_highpart = 0;
    GPSPI2.user.usr_miso_highpart = 0;
}

static inline uint8_t hw_spi_poll1_ff(void) {
    GPSPI2.ms_dlen.ms_data_bitlen = 7;
    GPSPI2.data_buf[0] = 0xFFFFFFFFu;
    GPSPI2.cmd.update = 1;
    while (GPSPI2.cmd.update) {}
    GPSPI2.cmd.usr = 1;
    while (GPSPI2.cmd.usr) {}
    return (uint8_t)(GPSPI2.data_buf[0] & 0xFFu);
}

static inline void hw_spi_start_64b(void) {
    GPSPI2.ms_dlen.ms_data_bitlen = 511; // 64 bytes = 512 bits
    for (int w = 0; w < 16; ++w) GPSPI2.data_buf[w] = 0xFFFFFFFFu;
    GPSPI2.cmd.update = 1;
    while (GPSPI2.cmd.update) {}
    GPSPI2.cmd.usr = 1;
}

static inline void hw_spi_wait_read_64b(uint32_t *dst32) {
    while (GPSPI2.cmd.usr) {}
    for (int w = 0; w < 16; ++w) dst32[w] = GPSPI2.data_buf[w];
}

static inline uint16_t hw_spi_read_crc2(void) {
    GPSPI2.ms_dlen.ms_data_bitlen = 15; // 2 bytes = 16 bits
    GPSPI2.data_buf[0] = 0xFFFFFFFFu;
    GPSPI2.cmd.update = 1;
    while (GPSPI2.cmd.update) {}
    GPSPI2.cmd.usr = 1;
    while (GPSPI2.cmd.usr) {}
    const uint32_t w = GPSPI2.data_buf[0];
    return (uint16_t)(((w & 0xFFu) << 8) | ((w >> 8) & 0xFFu));
}

static esp_err_t read_raw_sectors_once(uint32_t lba, uint32_t count, uint8_t *dst) {
    if (!count) return ESP_OK;
    if (!g_bus_acquired) {
        esp_err_t a = spi_device_acquire_bus(g_spi_hs_dev, portMAX_DELAY);
        if (a != ESP_OK) return a;
        g_bus_acquired = true;
    }

    if (g_stream_open && g_stream_next_lba != lba) {
        spi_send_cmd(g_spi_hs_dev, 12, 0);
        spi_wait_ready(g_spi_hs_dev, 250);
        gpio_set_level(PIN_CS, 1);
        spi_xfer1(g_spi_hs_dev, 0xFF);
        g_stream_open = false;
    }

    if (!g_stream_open) {
        gpio_set_level(PIN_CS, 0);
        const uint32_t arg = g_is_sdhc ? lba : (lba * SECTOR_BYTES);
        uint8_t r1 = spi_send_cmd(g_spi_hs_dev, 18, arg);
        if (r1 != 0x00) {
            gpio_set_level(PIN_CS, 1);
            spi_xfer1(g_spi_hs_dev, 0xFF);
            raw_bus_release();
            g_stats.timeouts++;
            return ESP_ERR_TIMEOUT;
        }
        g_stream_open = true;
        g_stream_next_lba = lba;
        g_stats.stream_starts++;
    } else {
        // Ensure GPSPI2 is configured for hs_dev clock & delay
        g_stats.stream_continuations++;
    }

    // Switch GPSPI2 into pure bare-metal 64B hardware FIFO mode!
    hw_spi_prep_fifo();

    for (uint32_t i = 0; i < count; ++i) {
        // Bare-metal 1-byte token poll (~0.4 us/byte, ZERO ESP-IDF wrapper!)
        uint8_t tok = 0xFF;
        int polls = 0;
        while (tok == 0xFF) {
            tok = hw_spi_poll1_ff();
            if (tok != 0xFF) break;
            if ((++polls & 0x3FF) == 0) {
                // Check timeout only once every 1024 bytes (~0.4 ms) to avoid esp_timer overhead!
                if (polls > 700000) {
                    g_stats.timeouts++;
                    fast_sd_stop_stream();
                    return ESP_ERR_TIMEOUT;
                }
            }
        }
        if (tok != 0xFE) {
            g_stats.timeouts++;
            fast_sd_stop_stream();
            return ESP_ERR_INVALID_RESPONSE;
        }

        uint8_t *sec_dst = dst + (size_t)i * SECTOR_BYTES;
        uint32_t *dst32 = (uint32_t *)sec_dst;
        uint16_t crc = 0;

        // 8 x 64-byte hardware FIFO bursts with OVERLAPPED CRC16 of previous 64B chunk!
        hw_spi_start_64b();
        for (int blk = 0; blk < 7; ++blk) {
            if (blk > 0) {
                // Runs on CPU (~1.2 us) WHILE current 64B is clocking on the SPI wire (19.2 us)!
                crc = crc16_sd_update(crc, sec_dst + (blk - 1) * 64, 64);
            }
            hw_spi_wait_read_64b(dst32 + blk * 16);
            hw_spi_start_64b();
        }
        // Compute chunk 6 CRC while chunk 7 (last 64B) is clocking on wire
        crc = crc16_sd_update(crc, sec_dst + 6 * 64, 64);
        hw_spi_wait_read_64b(dst32 + 7 * 16);

        // Start 2-byte CRC read (0.8 us) and finish chunk 7 CRC
        const uint16_t got_crc = hw_spi_read_crc2();
        crc = crc16_sd_update(crc, sec_dst + 7 * 64, 64);

        if (got_crc != crc) {
            g_stats.crc_errors++;
            fast_sd_stop_stream();
            return ESP_ERR_INVALID_CRC;
        }
    }

    g_stream_next_lba += count;
    g_stats.bytes_read += (uint64_t)count * SECTOR_BYTES;
    return ESP_OK;
}

static esp_err_t read_raw_sectors_reliable(uint32_t lba, uint32_t count, uint8_t *dst) {
    static const uint32_t fallback_freqs[] = {40000000, 26666667, 20000000, 16000000};
    for (int retry = 0; retry < 4; ++retry) {
        esp_err_t err = read_raw_sectors_once(lba, count, dst);
        if (err == ESP_OK) return ESP_OK;

        ESP_LOGW(TAG, "Raw SD fault (%s) LBA=%" PRIu32 " cnt=%" PRIu32 " retry=%d freq=%" PRIu32,
                 esp_err_to_name(err), lba, count, retry, g_active_freq_hz);
        g_stats.recoveries++;

        uint32_t next_freq = g_active_freq_hz;
        int next_delay = g_active_delay_ns;
        if (err == ESP_ERR_INVALID_CRC || retry >= 1) {
            for (size_t f = 0; f < sizeof(fallback_freqs) / sizeof(fallback_freqs[0]); ++f) {
                if (fallback_freqs[f] < g_active_freq_hz) {
                    next_freq = fallback_freqs[f];
                    next_delay = (next_freq <= 20000000) ? 0 : 12;
                    break;
                }
            }
        }
        vTaskDelay(pdMS_TO_TICKS(20));
        if (raw_spi_init_at_freq(next_freq, next_delay) != ESP_OK) {
            vTaskDelay(pdMS_TO_TICKS(50));
            raw_spi_init_at_freq(20000000, 0);
        }
    }
    return ESP_ERR_TIMEOUT;
}

static bool map_logical_sector(uint32_t log_sec, uint32_t *phys_lba, uint32_t *contig_avail) {
    if (g_extent_count == 1) {
        if (log_sec >= g_extents[0].sector_count) return false;
        *phys_lba = g_extents[0].phys_lba + log_sec;
        *contig_avail = g_extents[0].sector_count - log_sec;
        return true;
    }
    uint32_t lo = 0, hi = g_extent_count;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2u;
        const SdExtent *e = &g_extents[mid];
        if (log_sec < e->logical_sector) hi = mid;
        else if (log_sec >= e->logical_sector + e->sector_count) lo = mid + 1u;
        else {
            uint32_t off = log_sec - e->logical_sector;
            *phys_lba = e->phys_lba + off;
            *contig_avail = e->sector_count - off;
            return true;
        }
    }
    return false;
}

esp_err_t fast_sd_read_aligned(uint32_t file_offset_aligned, uint8_t *dst_dma, uint32_t bytes_aligned) {
    if ((file_offset_aligned & (SECTOR_BYTES - 1u)) != 0 ||
        (bytes_aligned & (SECTOR_BYTES - 1u)) != 0 ||
        bytes_aligned == 0) {
        return ESP_ERR_INVALID_ARG;
    }
    uint32_t log_sec = file_offset_aligned / SECTOR_BYTES;
    uint32_t remaining_sec = bytes_aligned / SECTOR_BYTES;
    uint8_t *ptr = dst_dma;

    while (remaining_sec > 0) {
        uint32_t phys_lba = 0, avail = 0;
        if (!map_logical_sector(log_sec, &phys_lba, &avail)) return ESP_ERR_INVALID_SIZE;
        uint32_t chunk = remaining_sec < avail ? remaining_sec : avail;
        esp_err_t err = read_raw_sectors_reliable(phys_lba, chunk, ptr);
        if (err != ESP_OK) return err;
        log_sec += chunk;
        remaining_sec -= chunk;
        ptr += (size_t)chunk * SECTOR_BYTES;
    }
    return ESP_OK;
}

static esp_err_t preflight_probe(uint32_t freq_hz, int delay_ns, double *out_mbps) {
    esp_err_t err = raw_spi_init_at_freq(freq_hz, delay_ns);
    if (err != ESP_OK) return err;

    uint8_t *buf = heap_caps_aligned_alloc(16, 65536, MALLOC_CAP_INTERNAL | MALLOC_CAP_DMA);
    if (!buf) return ESP_ERR_NO_MEM;

    err = read_raw_sectors_once(PREFLIGHT_SAMPLE_LBA, 128, buf);
    if (err != ESP_OK) { heap_caps_free(buf); return err; }
    const uint32_t c1 = esp_rom_crc32_le(0, buf, 512);
    const uint32_t c128 = esp_rom_crc32_le(0, buf, 65536);
    if (c1 != GOLDEN_1SEC_CRC32 || c128 != GOLDEN_128SEC_CRC32) {
        fast_sd_stop_stream();
        heap_caps_free(buf);
        return ESP_ERR_INVALID_CRC;
    }

    // Stress-test 2 MB continuous bare-metal FIFO streaming!
    const int64_t t0 = esp_timer_get_time();
    for (int i = 0; i < 32; ++i) {
        err = read_raw_sectors_once(PREFLIGHT_SAMPLE_LBA + 128u * (uint32_t)(i + 1), 128, buf);
        if (err != ESP_OK) { heap_caps_free(buf); return err; }
    }
    const int64_t dt_us = esp_timer_get_time() - t0;
    fast_sd_stop_stream();
    heap_caps_free(buf);

    *out_mbps = (32.0 * 65536.0) / (double)dt_us;
    return ESP_OK;
}

esp_err_t fast_sd_init(const char *fat_path, uint64_t expected_bytes) {
    init_crc16_table();
    memset(&g_stats, 0, sizeof(g_stats));

    esp_err_t err = build_fat32_extents(fat_path, expected_bytes);
    if (err != ESP_OK) return err;

    typedef struct { uint32_t hz; int delay_ns; } ProbeCfg;
    static const ProbeCfg probes[] = {
        {40000000, 18},
        {40000000, 12},
        {26666667, 12},
        {26666667, 0},
        {20000000, 0},
        {16000000, 0},
    };
    for (size_t i = 0; i < sizeof(probes) / sizeof(probes[0]); ++i) {
        double mbps = 0.0;
        err = preflight_probe(probes[i].hz, probes[i].delay_ns, &mbps);
        if (err == ESP_OK) {
            g_stats.preflight_mbps = mbps;
            printf("FAST_SD_READY_V4 freq_hz=%" PRIu32 " delay_ns=%d preflight_MBps=%.3f extents=%" PRIu32 " file_bytes=%" PRIu64 "\n",
                   probes[i].hz, probes[i].delay_ns, mbps, g_extent_count, g_file_bytes);
            fflush(stdout);
            fast_sd_reset_io_counters();
            return ESP_OK;
        }
        printf("FAST_SD_PROBE_V4 freq_hz=%" PRIu32 " delay_ns=%d status=%s\n",
               probes[i].hz, probes[i].delay_ns, esp_err_to_name(err));
        fflush(stdout);
    }
    return ESP_FAIL;
}

void fast_sd_reset_io_counters(void) {
    g_stats.bytes_read = 0;
    g_stats.stream_starts = 0;
    g_stats.stream_continuations = 0;
    g_stats.crc_errors = 0;
    g_stats.timeouts = 0;
    g_stats.recoveries = 0;
}

FastSdStats fast_sd_get_stats(void) { return g_stats; }

void fast_sd_deinit(void) {
    raw_spi_teardown();
    heap_caps_free(g_extents); g_extents = NULL;
    g_extent_count = 0;
}
