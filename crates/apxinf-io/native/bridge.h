#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* A byte range of the source file into a byte range of a slot buffer. */
typedef struct {
    uint64_t file_offset;
    uint64_t dst_offset;
    uint64_t len;
} ApxIoExtent;

/* A reserved ring slot and its generation. */
typedef struct {
    uint32_t slot;
    uint64_t generation;
} ApxIoLease;

/* A device-selected round: its slot, generation, and engine-assigned select
 * sequence number the selection command buffer must signal. */
typedef struct {
    uint32_t slot;
    uint64_t generation;
    uint64_t select_value;
} ApxIoStep;

/* Return codes shared with the Rust half. */
enum {
    APX_IO_OK = 0,
    APX_IO_UNAVAILABLE = 1,
    APX_IO_OPEN = 2,
    APX_IO_INVALID_EXTENT = 3,
    APX_IO_DEVICE = 4,
    APX_IO_CANCELLED = 5,
    APX_IO_CONFIG = 6,
};

/* Thread-local message for the last failure, valid until the next call. */
const char *apx_io_error(void);

int32_t apx_io_engine_open(const char *path, uint64_t slot_bytes, uint32_t slot_count,
                           uint32_t max_loads, int32_t priority, uint64_t *out_file_len,
                           void **out);
void apx_io_engine_free(void *e);
int32_t apx_io_submit(void *e, const ApxIoExtent *extents, uintptr_t n, ApxIoLease *out);
int32_t apx_io_round_status(void *e, ApxIoLease l);
int32_t apx_io_lease_error(void *e, ApxIoLease l, const char **out_msg);
int32_t apx_io_lease_wait(void *e, ApxIoLease l);
int32_t apx_io_cancel(void *e, ApxIoLease l, int32_t *out_reclaimed);
int32_t apx_io_reset(void *e);
void *apx_io_slot_buffer(void *e, uint32_t slot);
void apx_io_encode_wait(void *e, void *cb, ApxIoLease l);
void apx_io_encode_signal(void *e, void *cb, ApxIoLease l, int32_t consume);

/* Device-produced request list. */
int32_t apx_io_bind_source(void *e, uint32_t capacity, uint64_t page_base,
                           uint64_t page_bytes, void **out);
int32_t apx_io_source_next_step(void *e, ApxIoStep *out);
void *apx_io_source_index_buffer(void *e, uint32_t slot);
void apx_io_source_encode_signal(void *e, void *cb, uint64_t select_value);
void apx_io_source_abandon(void *e, uint64_t select_value);

/* Harness and probe helpers. Returned objects are retained; free with
 * apx_io_release. Pointers handed back by apx_io_slot_buffer /
 * apx_io_source_index_buffer are engine-owned and must not be released. */
void *apx_io_gpu_queue_new(void *e);
void *apx_io_cmdbuf_new(void *q);
void apx_io_cmdbuf_commit(void *cb);
void apx_io_cmdbuf_wait(void *cb);
int32_t apx_io_compile_msl(void *e, const char *src, const char *f, void **out);
void *apx_io_buffer_new(void *e, uint64_t bytes);
const uint8_t *apx_io_buffer_contents(void *b);
void apx_io_release(void *obj);
void apx_io_dispatch(void *cb, void *pipe, void **buffers, uint32_t n_buffers,
                     const uint32_t *scalars, uint32_t n_scalars, uint64_t gx, uint64_t gy,
                     uint64_t gz, uint64_t tx, uint64_t ty, uint64_t tz);

/* One MTLIOCommandBuffer, one load, one wait, bypassing the ring: the harness's
 * control beside the engine. Returns elapsed seconds, or a negative value. */
double apx_io_raw_read(void *e, void *buffer, uint64_t dst_offset, uint64_t file_offset,
                       uint64_t len);

#ifdef __cplusplus
}
#endif
