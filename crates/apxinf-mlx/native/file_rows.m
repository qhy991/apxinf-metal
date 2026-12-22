// Metal I/O and direct 4 KiB-aligned F_NOCACHE positional I/O for MLX buffers.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <errno.h>
#include <fcntl.h>
#include <os/lock.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include "bridge.h"

enum { MaxLoads = 64, MaxBuffers = 8 };

API_AVAILABLE(macos(13.0))
@interface ApxMlxFiles : NSObject
@property(nonatomic, strong) id<MTLDevice> device;
@property(nonatomic, strong) id<MTLIOCommandQueue> queue;
@property(nonatomic, strong) NSMutableArray<id<MTLIOFileHandle>> *files;
@end

@implementation ApxMlxFiles
@end

int apx_mlx_files_open(const char *const *paths, size_t count, void **out) {
    @autoreleasepool {
        if (@available(macOS 13.0, *)) {
            @try {
                ApxMlxFiles *set = [ApxMlxFiles new];
                set.device = MTLCreateSystemDefaultDevice();
                if (!set.device) return apx_mlx_io_fail("Metal device unavailable");
                MTLIOCommandQueueDescriptor *desc = [MTLIOCommandQueueDescriptor new];
                desc.type = MTLIOCommandQueueTypeConcurrent;
                desc.maxCommandBufferCount = MaxBuffers;
                NSError *error = nil;
                set.queue = [set.device newIOCommandQueueWithDescriptor:desc error:&error];
                if (!set.queue) return apx_mlx_io_fail(error.localizedDescription.UTF8String);
                set.files = [NSMutableArray arrayWithCapacity:count];
                for (size_t i = 0; i < count; ++i) {
                    NSURL *url = [NSURL fileURLWithFileSystemRepresentation:paths[i]
                                                              isDirectory:NO relativeToURL:nil];
                    id<MTLIOFileHandle> file = [set.device newIOFileHandleWithURL:url error:&error];
                    if (!file) return apx_mlx_io_fail(error.localizedDescription.UTF8String);
                    [set.files addObject:file];
                }
                *out = (__bridge_retained void *)set;
                return 0;
            } @catch (NSException *e) {
                return apx_mlx_io_fail(e.reason.UTF8String);
            }
        }
        return apx_mlx_io_fail("Metal I/O requires macOS 13 or newer");
    }
}

void apx_mlx_files_free(void *files) {
    @autoreleasepool {
        (void)CFBridgingRelease(files);
    }
}

int apx_mlx_files_read(void *files, const ApxMlxBatch *batches, size_t count) {
    if (!count || count > MaxBuffers)
        return apx_mlx_io_fail("invalid Metal I/O request count");
    @autoreleasepool {
        if (@available(macOS 13.0, *)) {
            ApxMlxFiles *set = (__bridge ApxMlxFiles *)files;
            id<MTLIOCommandBuffer> commands[MaxBuffers] = {nil};
            size_t submitted = 0;
            @try {
                // Encode the entire group before the first commit. A malformed
                // destination must never leave behind a partially submitted group.
                for (size_t i = 0; i < count; ++i) {
                    const ApxMlxBatch *batch = &batches[i];
                    if (!batch->count || batch->count > MaxLoads)
                        return apx_mlx_io_fail("invalid Metal I/O batch size");
                    commands[i] = [set.queue commandBuffer];
                    if (!commands[i]) return apx_mlx_io_fail("no Metal I/O command buffer");
                    for (size_t j = 0; j < batch->count; ++j) {
                        const ApxMlxRead *r = &batch->reads[j];
                        id<MTLBuffer> dst = (__bridge id<MTLBuffer>)r->buffer;
                        if (r->file >= set.files.count || ![dst conformsToProtocol:@protocol(MTLBuffer)] ||
                            dst.device != set.device || r->dest_offset > dst.length ||
                            !r->bytes || r->bytes > dst.length - r->dest_offset)
                            return apx_mlx_io_fail("invalid Metal I/O destination or file");
                        [commands[i] loadBuffer:dst offset:r->dest_offset size:r->bytes
                                   sourceHandle:set.files[r->file]
                             sourceHandleOffset:r->source_offset];
                    }
                }
                @try {
                    for (; submitted < count; ++submitted)
                        [commands[submitted] commit];
                } @finally {
                    // Drain all writers before any destination can be recycled,
                    // including when another command failed or was cancelled.
                    for (size_t i = 0; i < submitted; ++i)
                        [commands[i] waitUntilCompleted];
                }
                for (size_t i = 0; i < submitted; ++i) {
                    if (commands[i].status != MTLIOStatusComplete)
                        return apx_mlx_io_fail(commands[i].error.localizedDescription.UTF8String
                                               ?: "Metal I/O command did not complete");
                }
                return 0;
            } @catch (NSException *e) {
                return apx_mlx_io_fail(e.reason.UTF8String);
            }
        }
        return apx_mlx_io_fail("Metal I/O requires macOS 13 or newer");
    }
}

int apx_mlx_recommended_working_set_size(size_t *out) {
    if (!out) return apx_mlx_io_fail("null working set output pointer");
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) return apx_mlx_io_fail("Metal device unavailable");
        *out = (size_t)device.recommendedMaxWorkingSetSize;
        return 0;
    }
}

int apx_mlx_physical_memory_size(size_t *out) {
    if (!out) return apx_mlx_io_fail("null physical memory output pointer");
    @autoreleasepool {
        *out = (size_t)[NSProcessInfo processInfo].physicalMemory;
        return 0;
    }
}

enum { Align4K = 4096, BounceChunk = 12 * 1024 * 1024, MaxDirectLanes = 16 };

typedef struct {
    int *fds;
    size_t *lengths;
    size_t count;
    int nocache;
    uint8_t *bounces[MaxDirectLanes];
    size_t bounce_cap;
    os_unfair_lock bounce_lock;
} ApxMlxDirectFiles;

int apx_mlx_direct_files_open(const char *const *paths, size_t count, int nocache, void **out) {
    if (!paths || !count || !out)
        return apx_mlx_io_fail("invalid direct file open arguments");
    ApxMlxDirectFiles *df = calloc(1, sizeof(*df));
    if (!df) return apx_mlx_io_fail("out of memory opening direct files");
    df->fds = malloc(count * sizeof(int));
    df->lengths = malloc(count * sizeof(size_t));
    if (!df->fds || !df->lengths) {
        free(df->fds);
        free(df->lengths);
        free(df);
        return apx_mlx_io_fail("out of memory allocating direct file tables");
    }
    for (size_t i = 0; i < count; ++i) df->fds[i] = -1;
    df->count = count;
    df->nocache = nocache ? 1 : 0;
    df->bounce_cap = (BounceChunk + 2 * Align4K) & ~(size_t)(Align4K - 1);
    df->bounce_lock = OS_UNFAIR_LOCK_INIT;

    for (size_t i = 0; i < count; ++i) {
        int fd = open(paths[i], O_RDONLY);
        if (fd < 0) {
            int err = errno;
            apx_mlx_direct_files_free(df);
            return apx_mlx_io_fail(strerror(err));
        }
        df->fds[i] = fd;
        if (df->nocache) {
            if (fcntl(fd, F_NOCACHE, 1) == -1) {
                int err = errno;
                apx_mlx_direct_files_free(df);
                return apx_mlx_io_fail(strerror(err));
            }
            (void)fcntl(fd, F_RDAHEAD, 0);
        } else {
            (void)fcntl(fd, F_RDAHEAD, 0);
        }
        struct stat st;
        if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
            int err = errno;
            apx_mlx_direct_files_free(df);
            return apx_mlx_io_fail(err ? strerror(err) : "direct I/O requires regular files");
        }
        df->lengths[i] = (size_t)st.st_size;
    }
    *out = df;
    return 0;
}

void apx_mlx_direct_files_free(void *files) {
    if (!files) return;
    ApxMlxDirectFiles *df = (ApxMlxDirectFiles *)files;
    if (df->fds) {
        for (size_t i = 0; i < df->count; ++i) {
            if (df->fds[i] >= 0) close(df->fds[i]);
        }
        free(df->fds);
    }
    for (size_t i = 0; i < MaxDirectLanes; ++i) {
        free(df->bounces[i]);
    }
    free(df->lengths);
    free(df);
}

static uint8_t *ensure_bounce_buffer(ApxMlxDirectFiles *df, size_t worker_idx) {
    if (worker_idx >= MaxDirectLanes) return NULL;
    uint8_t *buf = df->bounces[worker_idx];
    if (buf) return buf;
    os_unfair_lock_lock(&df->bounce_lock);
    buf = df->bounces[worker_idx];
    if (!buf) {
        void *raw = NULL;
        if (posix_memalign(&raw, Align4K, df->bounce_cap) == 0 && raw) {
            df->bounces[worker_idx] = (uint8_t *)raw;
            buf = (uint8_t *)raw;
        }
    }
    os_unfair_lock_unlock(&df->bounce_lock);
    return buf;
}

static int pread_exact(int fd, uint8_t *dst, size_t len, uint64_t offset) {
    size_t done = 0;
    while (done < len) {
        ssize_t n = pread(fd, dst + done, len - done, (off_t)(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return errno ? errno : EIO;
        }
        if (n == 0) return EIO;
        done += (size_t)n;
    }
    return 0;
}

static int read_one_direct(int fd, size_t file_len, int nocache, uint64_t source_offset,
                           uint8_t *dst, size_t bytes, uint8_t *bounce) {
    const uint64_t mask = (uint64_t)(Align4K - 1);
    if (!nocache ||
        ((source_offset & mask) == 0 && (bytes & (Align4K - 1)) == 0 &&
         (((uintptr_t)dst) & (Align4K - 1)) == 0)) {
        return pread_exact(fd, dst, bytes, source_offset);
    }
    size_t done = 0;
    while (done < bytes) {
        size_t chunk = bytes - done;
        if (chunk > BounceChunk) chunk = BounceChunk;
        uint64_t raw_off = source_offset + done;
        uint64_t a_off = raw_off & ~mask;
        size_t lead = (size_t)(raw_off - a_off);
        size_t a_len = (lead + chunk + Align4K - 1) & ~(size_t)(Align4K - 1);
        size_t avail = file_len - (size_t)a_off;
        if (a_len > avail) a_len = avail;
        int err = pread_exact(fd, bounce, a_len, a_off);
        if (err != 0) return err;
        memcpy(dst + done, bounce + lead, chunk);
        done += chunk;
    }
    return 0;
}

int apx_mlx_direct_files_read(void *files, const ApxMlxDirectRead *reads,
                              size_t count, size_t lanes) {
    if (!files || !reads || !count)
        return apx_mlx_io_fail("invalid direct file read arguments");
    ApxMlxDirectFiles *df = (ApxMlxDirectFiles *)files;
    for (size_t i = 0; i < count; ++i) {
        const ApxMlxDirectRead *r = &reads[i];
        if (r->file >= df->count || !r->dest_ptr || !r->bytes ||
            r->source_offset > df->lengths[r->file] ||
            r->bytes > df->lengths[r->file] - r->source_offset) {
            return apx_mlx_io_fail("invalid direct read file, destination or byte range");
        }
    }

    size_t workers = lanes ? lanes : 4;
    if (workers > MaxDirectLanes) workers = MaxDirectLanes;
    if (workers > count) workers = count;

    __block _Atomic size_t cursor = 0;
    __block _Atomic int failed = 0;
    __block os_unfair_lock err_lock = OS_UNFAIR_LOCK_INIT;
    __block int first_errno = 0;

    void (^worker_fn)(size_t) = ^(size_t worker_idx) {
        uint8_t *bounce = NULL;
        if (df->nocache) {
            bounce = ensure_bounce_buffer(df, worker_idx);
            if (!bounce) {
                os_unfair_lock_lock(&err_lock);
                if (!first_errno) first_errno = ENOMEM;
                os_unfair_lock_unlock(&err_lock);
                atomic_store_explicit(&failed, 1, memory_order_release);
                return;
            }
        }
        for (;;) {
            if (atomic_load_explicit(&failed, memory_order_acquire)) break;
            size_t idx = atomic_fetch_add_explicit(&cursor, 1, memory_order_relaxed);
            if (idx >= count) break;
            const ApxMlxDirectRead *r = &reads[idx];
            int err = read_one_direct(df->fds[r->file], df->lengths[r->file], df->nocache,
                                      (uint64_t)r->source_offset,
                                      (uint8_t *)r->dest_ptr, r->bytes, bounce);
            if (err != 0) {
                os_unfair_lock_lock(&err_lock);
                if (!first_errno) first_errno = err;
                os_unfair_lock_unlock(&err_lock);
                atomic_store_explicit(&failed, 1, memory_order_release);
                break;
            }
        }
    };

    if (workers == 1) {
        worker_fn(0);
    } else {
        dispatch_apply(workers, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), worker_fn);
    }

    if (atomic_load_explicit(&failed, memory_order_acquire)) {
        return apx_mlx_io_fail(first_errno ? strerror(first_errno) : "direct file read failed");
    }
    return 0;
}

typedef struct {
    int fd;
    size_t capacity;
} ApxMlxDirectWriter;

int apx_mlx_direct_writer_open(const char *path, size_t capacity_bytes, void **out) {
    if (!path || !capacity_bytes || !out)
        return apx_mlx_io_fail("invalid direct writer arguments");
    int fd = open(path, O_RDWR | O_CREAT, 0600);
    if (fd < 0) return apx_mlx_io_fail(strerror(errno));
    if (fcntl(fd, F_NOCACHE, 1) == -1) {
        int err = errno;
        close(fd);
        return apx_mlx_io_fail(strerror(err));
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        int err = errno;
        close(fd);
        return apx_mlx_io_fail(strerror(err));
    }
    if ((size_t)st.st_size != capacity_bytes) {
        if (ftruncate(fd, (off_t)capacity_bytes) != 0) {
            int err = errno;
            close(fd);
            return apx_mlx_io_fail(strerror(err));
        }
    }
    ApxMlxDirectWriter *w = calloc(1, sizeof(*w));
    if (!w) {
        close(fd);
        return apx_mlx_io_fail("out of memory allocating direct writer");
    }
    w->fd = fd;
    w->capacity = capacity_bytes;
    *out = w;
    return 0;
}

void apx_mlx_direct_writer_free(void *writer) {
    if (!writer) return;
    ApxMlxDirectWriter *w = (ApxMlxDirectWriter *)writer;
    if (w->fd >= 0) close(w->fd);
    free(w);
}

int apx_mlx_direct_writer_pwrite(void *writer, size_t offset, const uint8_t *src, size_t bytes) {
    if (!writer || !src || !bytes)
        return apx_mlx_io_fail("invalid direct write arguments");
    ApxMlxDirectWriter *w = (ApxMlxDirectWriter *)writer;
    if (offset > w->capacity || bytes > w->capacity - offset)
        return apx_mlx_io_fail("direct write exceeds file capacity");
    size_t done = 0;
    while (done < bytes) {
        ssize_t n = pwrite(w->fd, src + done, bytes - done, (off_t)(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return apx_mlx_io_fail(strerror(errno));
        }
        if (n == 0) return apx_mlx_io_fail("short direct write");
        done += (size_t)n;
    }
    return 0;
}
