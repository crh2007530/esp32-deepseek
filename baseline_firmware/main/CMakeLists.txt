idf_component_register(SRCS "main.c" "sd_bench.c" "weight_stream.c"
                       INCLUDE_DIRS "." REQUIRES fatfs sdmmc driver esp_timer PRIV_REQUIRES esp_driver_usb_serial_jtag)
set_source_files_properties(main.c PROPERTIES COMPILE_OPTIONS "-O3")

if(DEFINED ENV{EDGE_SD_FULL_UPLOAD} AND "$ENV{EDGE_SD_FULL_UPLOAD}" STREQUAL "1")
    target_compile_definitions(${COMPONENT_LIB} PRIVATE DS_ENABLE_USB_FULL=1 DS_GGUF_CRC=0xfa416146u)
endif()
if(DEFINED ENV{EDGE_SD_KHZ} AND "$ENV{EDGE_SD_KHZ}" MATCHES "^[0-9]+$")
    target_compile_definitions(${COMPONENT_LIB} PRIVATE DS_SDSPI_KHZ=$ENV{EDGE_SD_KHZ})
endif()

if(DEFINED ENV{EDGE_DS_STEPS})
    target_compile_definitions(${COMPONENT_LIB} PRIVATE DS_STEP_OUTPUTS=$ENV{EDGE_DS_STEPS})
endif()
