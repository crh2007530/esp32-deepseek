#include "sd_bench.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <inttypes.h>
#include "sdkconfig.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "esp_heap_caps.h"
#include "esp_vfs_fat.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "weight_stream.h"
#include "driver/spi_common.h"
#include "driver/sdspi_host.h"
#include "sdmmc_cmd.h"

static const char *TAG="ER_SD";
#define MOUNT "/sd"
#ifndef DS_SDSPI_KHZ
#define DS_SDSPI_KHZ 10000
#endif
#define TESTFILE MOUNT "/er8m.bin"
#define MAX_LAT CONFIG_ER_BENCH_ITERS
#define SAMPLE_BYTES (128 * 1024)
static sdmmc_card_t *card;

#if CONFIG_FREERTOS_GENERATE_RUN_TIME_STATS
typedef struct { uint64_t idle_us; bool valid; } cpu_idle_sample_t;
static cpu_idle_sample_t sample_idle_time(void) {
    cpu_idle_sample_t out={0};
    UBaseType_t n=uxTaskGetNumberOfTasks();
    if (!n) return out;
    TaskStatus_t *tasks=heap_caps_malloc(n*sizeof(*tasks),MALLOC_CAP_INTERNAL|MALLOC_CAP_8BIT);
    if (!tasks) return out;
    uint64_t total=0;
    UBaseType_t used=uxTaskGetSystemState(tasks,n,&total);
    if (used) {
        for (UBaseType_t i=0;i<used;i++) {
            if (tasks[i].uxCurrentPriority==0 && strncmp(tasks[i].pcTaskName,"IDLE",4)==0)
                out.idle_us += (uint64_t)tasks[i].ulRunTimeCounter;
        }
        out.valid=true;
    }
    heap_caps_free(tasks);
    return out;
}
#else
typedef struct { uint64_t idle_us; bool valid; } cpu_idle_sample_t;
static cpu_idle_sample_t sample_idle_time(void) { return (cpu_idle_sample_t){0}; }
#endif
#ifdef CONFIG_ER_SD_SPI
static esp_err_t logged_sd_transaction(int slot, sdmmc_command_t *command) {
    const esp_err_t result = sdspi_host_do_transaction(slot, command);
    if (result != ESP_OK) {
        ESP_LOGW(TAG, "SDSPI CMD%" PRIu32 " failed: %s",
                 command->opcode, esp_err_to_name(result));
    }
    return result;
}
#endif

esp_err_t er_sd_mount(void) {
    esp_vfs_fat_sdmmc_mount_config_t m={.format_if_mount_failed=false,.max_files=4,.allocation_unit_size=16*1024};
#ifdef CONFIG_ER_SD_MMC
    sdmmc_host_t host=SDMMC_HOST_DEFAULT(); host.max_freq_khz=SDMMC_FREQ_DEFAULT;
    sdmmc_slot_config_t slot=SDMMC_SLOT_CONFIG_DEFAULT(); slot.width=1;
    slot.clk=CONFIG_ER_SD_CLK; slot.cmd=CONFIG_ER_SD_CMD; slot.d0=CONFIG_ER_SD_D0;
    return esp_vfs_fat_sdmmc_mount(MOUNT,&host,&slot,&m,&card);
#else
    ESP_LOGI(TAG, "SDSPI GPIO CLK=%d MOSI=%d MISO=%d CS=%d max_khz=%d",
             CONFIG_ER_SD_SCLK, CONFIG_ER_SD_MOSI, CONFIG_ER_SD_MISO, CONFIG_ER_SD_CS, DS_SDSPI_KHZ);
    sdmmc_host_t host=SDSPI_HOST_DEFAULT(); host.max_freq_khz=DS_SDSPI_KHZ;
    host.do_transaction = logged_sd_transaction;
    spi_bus_config_t bus={.mosi_io_num=CONFIG_ER_SD_MOSI,.miso_io_num=CONFIG_ER_SD_MISO,
        .sclk_io_num=CONFIG_ER_SD_SCLK,.quadwp_io_num=-1,.quadhd_io_num=-1,.max_transfer_sz=256*1024};
    esp_err_t e=spi_bus_initialize(host.slot,&bus,SPI_DMA_CH_AUTO); if(e!=ESP_OK && e!=ESP_ERR_INVALID_STATE)return e;
    sdspi_device_config_t dev=SDSPI_DEVICE_CONFIG_DEFAULT(); dev.gpio_cs=CONFIG_ER_SD_CS; dev.host_id=host.slot;
    return esp_vfs_fat_sdspi_mount(MOUNT,&host,&dev,&m,&card);
#endif
}
static esp_err_t ensure_file(void) {
    const size_t total=(size_t)CONFIG_ER_BENCH_MIB*1024*1024;
    FILE *f=fopen(TESTFILE,"rb");
    if(f){
        if(fseek(f,0,SEEK_END)==0 && (size_t)ftell(f)==total){fclose(f);return ESP_OK;}
        fclose(f);
    }
    f=fopen(TESTFILE,"wb"); if(!f)return ESP_FAIL;
    const size_t chunk=64*1024; uint8_t *b=heap_caps_malloc(chunk,MALLOC_CAP_INTERNAL|MALLOC_CAP_8BIT);
    if(!b){fclose(f);return ESP_ERR_NO_MEM;} memset(b,0xA5,chunk);
    for(size_t n=0;n<total;n+=chunk){size_t z=total-n<chunk?total-n:chunk;if(fwrite(b,1,z,f)!=z){heap_caps_free(b);fclose(f);return ESP_FAIL;}}
    heap_caps_free(b);
    int failed=fclose(f)!=0;
    return failed?ESP_FAIL:ESP_OK;
}
static int cmp_u32(const void*a,const void*b){uint32_t x=*(const uint32_t*)a,y=*(const uint32_t*)b;return x<y?-1:x>y;}
static esp_err_t run_case(size_t block,int random_access) {
    const size_t file_size=(size_t)CONFIG_ER_BENCH_MIB*1024*1024;
    size_t it=file_size/block;
    size_t sample_limit = SAMPLE_BYTES / block;
    if (sample_limit == 0) sample_limit = 1;
    if (it > sample_limit) it = sample_limit;
    if (it > MAX_LAT) it = MAX_LAT;
    uint32_t *lat=heap_caps_malloc(it*sizeof(*lat),MALLOC_CAP_INTERNAL|MALLOC_CAP_8BIT);
    uint8_t *buf=heap_caps_malloc(block,MALLOC_CAP_INTERNAL|MALLOC_CAP_DMA|MALLOC_CAP_8BIT);
    if(!lat||!buf){
        ESP_LOGE(TAG,"alloc fail block=%u; this size exceeds current internal DMA heap", (unsigned)block);
        printf("CSV,%s,%u,0,0,0,0,0,0,0,0,-1,%u,%u,%u,%u,alloc_fail\n",
            random_access?"random":"sequential",(unsigned)block,
            (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
            (unsigned)heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL),
            (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM),
            (unsigned)heap_caps_get_minimum_free_size(MALLOC_CAP_SPIRAM));
        heap_caps_free(lat);heap_caps_free(buf);return ESP_ERR_NO_MEM;
    }
    FILE*f=fopen(TESTFILE,"rb"); if(!f){ESP_LOGE(TAG,"open test file failed");goto fail;}
    setvbuf(f,NULL,_IONBF,0);
    size_t maxoff=file_size>block?file_size-block:0;
    size_t bytes=0, done=0; uint64_t latency_sum=0; uint32_t rng=0x5eed1234u;
    cpu_idle_sample_t idle0=sample_idle_time(); int64_t t0=esp_timer_get_time();
    for(size_t i=0;i<it;i++){
        rng=rng*1664525u+1013904223u;
        size_t off=random_access?(size_t)(rng%(uint32_t)(maxoff+1)):(i*block);
        off=(off/512)*512;
        int64_t a=esp_timer_get_time(); if(fseek(f,(long)off,SEEK_SET)!=0)break;
        size_t n=fread(buf,1,block,f); int64_t d=esp_timer_get_time()-a;
        if (n != block) break;
        lat[done++] = (uint32_t)d;
        bytes += n;
        latency_sum += (uint32_t)d;
    }
    {int64_t elapsed=esp_timer_get_time()-t0;
     cpu_idle_sample_t idle1=sample_idle_time();
     double cpu_busy=-1.0;
     if(idle0.valid&&idle1.valid&&elapsed>0&&idle1.idle_us>=idle0.idle_us){
         uint64_t idle_delta=idle1.idle_us-idle0.idle_us;
         cpu_busy=100.0*(1.0-(double)idle_delta/(2.0*(double)elapsed));
         if (cpu_busy < 0.0) cpu_busy = 0.0;
         if (cpu_busy > 100.0) cpu_busy = 100.0;
     }
     if(done){qsort(lat,done,sizeof(*lat),cmp_u32);
       size_t i95=((done-1)*95)/100, i99=((done-1)*99)/100;
       printf("CSV,%s,%u,%u,%" PRIu64 ",%.3f,%.2f,%.2f,%u,%u,%u,%.2f,%u,%u,%u,%u,%s\n",
         random_access?"random":"sequential",(unsigned)block,(unsigned)done,(uint64_t)bytes,
         elapsed/1000000.0,elapsed?bytes/(elapsed*1.0):0.0,latency_sum/(double)done,(unsigned)lat[done/2],(unsigned)lat[i95],(unsigned)lat[i99],cpu_busy,
         (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),(unsigned)heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL),
         (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM),(unsigned)heap_caps_get_minimum_free_size(MALLOC_CAP_SPIRAM),
         done==it?"ok":"short_read");}}
    fclose(f);
    heap_caps_free(lat);heap_caps_free(buf); return done==it?ESP_OK:ESP_FAIL;
fail: heap_caps_free(lat); heap_caps_free(buf); return ESP_FAIL;
}
esp_err_t er_sd_bench_run(void) {
    esp_err_t e=er_sd_mount(); if(e!=ESP_OK){ESP_LOGE(TAG,"mount failed: %s",esp_err_to_name(e));return e;}
    sdmmc_card_print_info(stdout,card); e=ensure_file(); if(e!=ESP_OK)return e;
    puts("CSV,pattern,block_bytes,iterations,bytes,wall_s,MBps,avg_us,p50_us,p95_us,p99_us,cpu_busy_percent,internal_free,internal_min_free,psram_free,psram_min_free,status");
    const size_t sizes[]={512,4096,16384,65536,262144};
    for(size_t j=0;j<sizeof(sizes)/sizeof(sizes[0]);j++){
        (void)run_case(sizes[j],0);
        (void)run_case(sizes[j],1);
    }
    return ESP_OK;
}

esp_err_t er_weight_stream_bench_run(void) {
    const size_t blocks[]={512,4096,16384};
    const size_t target_bytes=SAMPLE_BYTES;
    puts("CSV,weight_q4,block_bytes,iterations,bytes,read_s,read_MBps,avg_read_us,avg_dot_us,expected_sum,actual_sum,internal_free,internal_min_free,psram_free,psram_min_free,status");
    for(size_t k=0;k<sizeof(blocks)/sizeof(blocks[0]);k++) {
        size_t block=blocks[k], values=block*2, iterations=target_bytes/block;
        er_weight_stream_t s;
        esp_err_t e=er_weight_stream_open(&s,TESTFILE,block,values,1);
        if(e!=ESP_OK) {
            printf("CSV,weight_q4,%u,0,0,0,0,0,0,0,0,%u,%u,%u,%u,alloc_fail\n",
                (unsigned)block,(unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
                (unsigned)heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL),
                (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM),
                (unsigned)heap_caps_get_minimum_free_size(MALLOC_CAP_SPIRAM));
            continue;
        }
        memset(s.activation,1,values);
        uint64_t read_us=0,dot_us=0; int32_t actual=0; int ok=1; size_t completed=0;
        int64_t wall0=esp_timer_get_time();
        for(size_t i=0;i<iterations;i++) {
            int64_t t=esp_timer_get_time();
            e=er_read_q4_block(&s,(uint64_t)i*block,block,values);
            read_us+=(uint64_t)(esp_timer_get_time()-t);
            if(e!=ESP_OK){ok=0;break;}
            t=esp_timer_get_time();
            actual=er_q4_dot_loaded(&s,values,s.activation);
            dot_us+=(uint64_t)(esp_timer_get_time()-t);
            ++completed;
            if(actual!=-(int32_t)block){ok=0;break;}
        }
        int64_t wall_us=esp_timer_get_time()-wall0;
        printf("CSV,weight_q4,%u,%u,%u,%.3f,%.2f,%.2f,%.2f,%d,%d,%u,%u,%u,%u,%s\n",
            (unsigned)block,(unsigned)completed,(unsigned)(completed*block),
            read_us/1000000.0,ok && read_us ? completed*block/(double)read_us : 0.0,
            ok ? read_us/(double)completed : 0.0,ok ? dot_us/(double)completed : 0.0,-(int)block,(int)actual,
            (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
            (unsigned)heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL),
            (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM),
            (unsigned)heap_caps_get_minimum_free_size(MALLOC_CAP_SPIRAM),
            ok&&wall_us>0?"ok":"mismatch_or_io_error");
        er_weight_stream_close(&s);
    }
    return ESP_OK;
}

