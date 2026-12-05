idf_component_register(SRCS "main.c" "fast_sd.c" "pie_kernels.S"
                       INCLUDE_DIRS "."
                       REQUIRES fatfs sdmmc driver esp_timer esp_driver_usb_serial_jtag)
set_source_files_properties(main.c fast_sd.c PROPERTIES COMPILE_OPTIONS "-O3")
