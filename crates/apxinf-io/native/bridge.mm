// Metal-native two-stage block I/O engine, Objective-C++ with ARC. One device
// and one MTLIOCommandQueue are shared process-wide, one MTLIOFileHandle is
// opened per engine, and each engine owns a ring of shared-storage slot buffers
// with two MTLSharedEvents per slot. Errors become -1 and a thread-local
// message; C++ exceptions are caught at the ABI boundary.
#include "bridge.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <Metal/MTLEvent.h>

#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <sys/stat.h>

namespace apxio {

thread_local std::string g_error;

int fail(const std::string &m) {
    g_error = m;
    return APX_IO_UNAVAILABLE;
}

int fail_code(int code, const std::string &m) {
    g_error = m;
    return code;
}

int fail_nserror(int code, const char *what, NSError *err) {
    g_error = std::string(what) + ": " +
              (err ? std::string(err.localizedDescription.UTF8String) : std::string("unknown error"));
    return code;
}

// A max-guarded CPU set: never rewind an event a GPU may already have passed.
void bump_event(id<MTLSharedEvent> ev, uint64_t v) {
    if (ev == nil) return;
    if ([ev signaledValue] < v) [ev setSignaledValue:v];
}

struct Slot {
    id<MTLBuffer> buffer = nil;
    id<MTLSharedEvent> fill = nil;
    id<MTLSharedEvent> consume = nil;
    // The selection signal for the device source's step on this slot, keyed by
    // the step's generation. Per-slot so a later step's signal can never release
    // an earlier step's wait, which a single dense counter would allow.
    id<MTLSharedEvent> select = nil;
    uint64_t generation = 0;
    bool leased = false;    // a Lease/SelectStep is outstanding for `generation`
    bool has_step = false;  // a device step for `generation` awaits the submitter
    bool abandoned = false; // the step was cancelled or dropped before the submitter ran
    bool committed = false; // an IO command buffer was committed for `generation`
    bool retired = false;   // that command buffer completed, status recorded
    bool has_status = false;
    long status = MTLIOStatusPending;
    std::string status_msg;
    id<MTLIOCommandBuffer> cb = nil;  // retained while in flight
};

struct PendingStep {
    uint32_t slot;
    uint64_t generation;
};

struct Core {
    id<MTLDevice> device = nil;
    id<MTLIOFileHandle> file_handle = nil;
    id<MTLIOCommandQueue> queue = nil;
    uint64_t file_len = 0;
    uint64_t slot_bytes = 0;
    uint32_t slot_count = 0;
    uint32_t max_loads = 0;
    std::vector<Slot> slots;

    std::mutex mu;
    std::condition_variable cv;

    bool sticky = false;
    std::string sticky_msg;
    bool stop = false;

    bool source_bound = false;
    uint32_t index_capacity = 0;
    uint64_t page_base = 0;
    uint64_t page_bytes = 0;
    std::vector<id<MTLBuffer>> index_buffers;  // one per slot
    std::deque<PendingStep> pending;
    std::thread submitter;

    void set_sticky(const std::string &m) {
        sticky = true;
        sticky_msg = m;
    }

    // A slot is allocatable once its lease is consumed, its pending device step
    // (if any) has been handed to the submitter, and (if committed) its command
    // buffer retired. The device step must hold the slot until the submitter
    // encodes it, because the consumer may recycle its lease before that thread
    // runs; `leased` alone cannot carry both meanings.
    bool allocatable(std::size_t i) const {
        const Slot &s = slots[i];
        return !s.leased && !s.has_step && (!s.committed || s.retired);
    }

    bool drainable() const {
        for (const Slot &s : slots) {
            if (s.committed && !s.retired) return false;
        }
        return true;
    }
};

struct ApxEngine {
    std::shared_ptr<Core> core;
};

std::shared_ptr<Core> core_of(void *e) {
    ApxEngine *eng = static_cast<ApxEngine *>(e);
    return eng ? eng->core : nullptr;
}

// The device and the IO command queue are process-wide and permanent. The Metal
// driver serves only the first sixteen MTLIOCommandQueues a process creates;
// every later queue accepts a committed command buffer whose completion handler
// never fires, so a queue opened per engine would wedge the seventeenth engine.
// Sharing one queue (the probes' own pattern) keeps every engine functional, and
// the cap is on queue creation, not on command buffers, since file-handle churn
// alone never wedges.
// The queue's priority is fixed at this one creation: the queue is process-wide,
// so a per-engine priority would silently rank unrelated engines against each
// other, and MTLIO offers no per-submit priority, so the engine does not offer
// one either.
struct SharedContext {
    id<MTLDevice> device = nil;
    id<MTLIOCommandQueue> queue = nil;
    NSError *queue_err = nil;
    // Self-test state, guarded by `mu` because many engines may open from
    // parallel threads and only one may run the probe.
    std::mutex mu;
    bool selftest_done = false;
    bool selftest_ok = false;
    std::string selftest_msg;
};

SharedContext *shared_context() {
    static SharedContext *ctx = []() -> SharedContext * {
        SharedContext *c = new SharedContext();
        c->device = MTLCreateSystemDefaultDevice();
        if (c->device == nil) return c;
        MTLIOCommandQueueDescriptor *desc = [MTLIOCommandQueueDescriptor new];
        desc.type = MTLIOCommandQueueTypeConcurrent;
        // The ring's per-engine backpressure bounds live command buffers by
        // slot_count; this pool is only generous enough that many engines never
        // block on each other when obtaining one.
        desc.maxCommandBufferCount = 64;
        desc.maxCommandsInFlight = 0;
        NSError *qerr = nil;
        c->queue = [c->device newIOCommandQueueWithDescriptor:desc error:&qerr];
        c->queue_err = qerr;
        return c;
    }();
    return ctx;
}

// One committed load through the just-opened queue. If a foreign component has
// already spent the process's sixteen IO-queue creations, the queue accepts
// this command buffer but its completion handler never fires; the only symptom
// of that state is that nothing ever completes, so the probe turns it into a
// loud, remembered failure instead of a hang. The probe read is clamped to the
// file's length: a shorter file is a valid engine input, and an unclamped read
// past its end fails the probe with a message that blames the queue pool.
bool io_queue_selftest(id<MTLDevice> dev, id<MTLIOCommandQueue> queue, id<MTLIOFileHandle> fh,
                       uint64_t file_len, std::string &msg) {
    const uint64_t kBytes = file_len < 4096 ? file_len : 4096;
    id<MTLBuffer> scratch = [dev newBufferWithLength:kBytes options:MTLResourceStorageModeShared];
    if (scratch == nil) {
        msg = "self-test: scratch buffer allocation failed";
        return false;
    }
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    id<MTLIOCommandBuffer> cb = [queue commandBuffer];
    if (cb == nil) {
        msg = "self-test: io command buffer allocation failed";
        return false;
    }
    [cb loadBuffer:scratch offset:0 size:kBytes sourceHandle:fh sourceHandleOffset:0];
    [cb addCompletedHandler:^(id<MTLIOCommandBuffer>) { dispatch_semaphore_signal(done); }];
    [cb commit];
    if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC)) != 0) {
        msg = "io queue self-test timed out after 1s: the process's sixteen "
              "MTLIOCommandQueue creations are likely spent by a foreign "
              "component, so this engine's loads would never complete";
        return false;
    }
    if ((long)[cb status] != MTLIOStatusComplete) {
        msg = "io queue self-test: load did not complete";
        return false;
    }
    return true;
}

// Encodes one batch into a freshly obtained IO command buffer. The caller holds
// `core->mu`; the command buffer is obtained outside the lock because it can
// block on maxCommandBufferCount while a completion handler needs the lock to
// retire the buffer that would free a slot.
int encode_into(std::shared_ptr<Core> core, id<MTLIOCommandBuffer> cb, uint32_t slot,
                uint64_t generation, const ApxIoExtent *extents, size_t n) {
    Slot &s = core->slots[slot];
    // The first use of a slot is generation 1; g-1 is 0, the event's initial
    // value, so it never waits.
    [cb waitForEvent:s.consume value:(generation - 1)];
    for (size_t i = 0; i < n; i++) {
        [cb loadBuffer:s.buffer
                 offset:extents[i].dst_offset
                   size:extents[i].len
           sourceHandle:core->file_handle
     sourceHandleOffset:extents[i].file_offset];
    }
    [cb signalEvent:s.fill value:generation];
    s.cb = cb;
    s.committed = true;
    s.retired = false;
    s.has_status = false;
    s.status = MTLIOStatusPending;
    [cb addCompletedHandler:^(id<MTLIOCommandBuffer> b) {
        std::lock_guard<std::mutex> lock(core->mu);
        Slot &sl = core->slots[slot];
        if (sl.generation == generation) {
            sl.status = (long)[b status];
            sl.has_status = true;
            sl.retired = true;
            if (sl.status != MTLIOStatusComplete) {
                // A consumer may already have encoded encodeWaitForEvent(fill,
                // generation); if the error came before the buffer's own
                // signalEvent, that wait must resolve or the consumer's command
                // buffer never completes. Signalling consume also unblocks the
                // next generation's leading wait.
                bump_event(sl.fill, generation);
                bump_event(sl.consume, generation);
            }
            if (sl.status == MTLIOStatusError) {
                NSError *err = [b error];
                sl.status_msg = err ? std::string(err.localizedDescription.UTF8String)
                                    : std::string("io command buffer error");
                core->set_sticky(sl.status_msg);
            }
            sl.cb = nil;
        }
        core->cv.notify_all();
    }];
    [cb commit];
    return APX_IO_OK;
}

// No IO will fill the slot. Signal both events so an already-encoded device
// wait resolves, and record the failure so the consumer's round_status reports
// it instead of reading whatever the slot already held. Caller holds `core->mu`.
void fail_step(Core &core, Slot &s, uint64_t generation, const std::string &msg) {
    bump_event(s.fill, generation);
    bump_event(s.consume, generation);
    s.retired = true;
    s.has_status = true;
    s.status = MTLIOStatusError;
    s.status_msg = msg;
    core.set_sticky(msg);
}

bool wait_for_select(const std::shared_ptr<Core> &core, id<MTLSharedEvent> ev, uint64_t v) {
    if (ev == nil) return false;
    // `waitUntilSignaledValue:` is the blocking API that fences the GPU's writes
    // to the shared index buffer before the CPU read; polling `signaledValue`
    // alone lets the submitter read a stale count.
    while ([ev signaledValue] < v) {
        [ev waitUntilSignaledValue:v timeoutMS:50];
        std::lock_guard<std::mutex> lock(core->mu);
        if (core->stop) return false;
    }
    return true;
}

void submitter_loop(std::shared_ptr<Core> core) {
    while (true) {
        PendingStep item;
        uint64_t capacity = 0, page_base = 0, page_bytes = 0, file_len = 0, max_loads = 0;
        id<MTLBuffer> idx = nil;
        id<MTLSharedEvent> ev = nil;
        {
            std::unique_lock<std::mutex> lock(core->mu);
            core->cv.wait(lock, [&] { return core->stop || !core->pending.empty(); });
            if (core->stop) return;
            item = core->pending.front();
            capacity = core->index_capacity;
            page_base = core->page_base;
            page_bytes = core->page_bytes;
            file_len = core->file_len;
            max_loads = core->max_loads;
            idx = core->index_buffers[item.slot];
            ev = core->slots[item.slot].select;
        }
        // The step's generation is the wait's value, and a previous round of
        // this slot has a strictly smaller generation, so no earlier signal can
        // release this wait and read the index buffer from a previous round.
        if (!wait_for_select(core, ev, item.generation)) return;

        const uint8_t *raw = static_cast<const uint8_t *>([idx contents]);
        const uint64_t count = *reinterpret_cast<const uint64_t *>(raw);
        const uint64_t *ids = reinterpret_cast<const uint64_t *>(raw + 8);

        // A count above index_capacity would index past the allocation, and
        // index_capacity <= max_loads is enforced at bind, so this one bound is
        // both the memory bound and the driver's loads-per-buffer bound.
        std::string why;
        std::vector<ApxIoExtent> extents;
        if (count > capacity || count > max_loads) {
            char buf[128];
            snprintf(buf, sizeof(buf),
                     "device step selected %llu pages, capacity is %llu", count, capacity);
            why = buf;
        }
        for (uint64_t k = 0; why.empty() && k < count; k++) {
            uint64_t p = ids[k];
            uint64_t span = 0, off = 0;
            if (__builtin_mul_overflow(p, page_bytes, &span) ||
                __builtin_add_overflow(page_base, span, &off) ||
                off > file_len || page_bytes > file_len - off) {
                char buf[160];
                snprintf(buf, sizeof(buf),
                         "device step page id %llu resolves past end of file (offset %llu, "
                         "file length %llu)", p, off, file_len);
                why = buf;
            } else {
                ApxIoExtent ex;
                ex.file_offset = off;
                ex.dst_offset = k * page_bytes;
                ex.len = page_bytes;
                extents.push_back(ex);
            }
        }

        id<MTLIOCommandBuffer> cb = [core->queue commandBuffer];
        std::unique_lock<std::mutex> lock(core->mu);
        Slot &s = core->slots[item.slot];
        if (s.generation == item.generation && !s.committed && !s.abandoned) {
            if (!why.empty()) {
                fail_step(*core, s, item.generation, why);
            } else if (cb == nil) {
                fail_step(*core, s, item.generation, "io command buffer allocation failed");
            } else if (encode_into(core, cb, item.slot, item.generation, extents.data(),
                                   extents.size()) != APX_IO_OK) {
                fail_step(*core, s, item.generation, g_error);
            }
        }
        s.has_step = false;
        core->pending.pop_front();
        core->cv.notify_all();
    }
}

// Validates extents against the frozen file length and the slot, and rejects
// overlapping destination ranges. Pure arithmetic on the metadata, no IO.
bool validate_extents(const Core &core, const ApxIoExtent *extents, size_t n, std::string &why) {
    if (n > core.max_loads) {
        why = "batch larger than max_loads_per_batch";
        return false;
    }
    std::vector<std::pair<uint64_t, uint64_t>> spans;
    spans.reserve(n);
    for (size_t i = 0; i < n; i++) {
        const ApxIoExtent &e = extents[i];
        if (e.len == 0) {
            why = "zero-length extent";
            return false;
        }
        if (e.file_offset > core.file_len || e.len > core.file_len - e.file_offset) {
            why = "file extent past end of file";
            return false;
        }
        if (e.dst_offset > core.slot_bytes || e.len > core.slot_bytes - e.dst_offset) {
            why = "destination span exceeds the slot";
            return false;
        }
        spans.emplace_back(e.dst_offset, e.dst_offset + e.len);
    }
    for (size_t i = 0; i < spans.size(); i++) {
        for (size_t j = i + 1; j < spans.size(); j++) {
            if (spans[i].first < spans[j].second && spans[j].first < spans[i].second) {
                why = "overlapping destination ranges";
                return false;
            }
        }
    }
    return true;
}

}  // namespace apxio

// -------------------------------------------------------------------- open

int32_t apx_io_engine_open(const char *path, uint64_t slot_bytes, uint32_t slot_count,
                           uint32_t max_loads, uint64_t *out_file_len, void **out) {
    @autoreleasepool {
        using namespace apxio;
        if (path == nullptr || out == nullptr || out_file_len == nullptr) {
            return fail_code(APX_IO_CONFIG, "null argument to apx_io_engine_open");
        }
        if (slot_bytes == 0 || slot_count == 0 || max_loads == 0) {
            return fail_code(APX_IO_CONFIG, "slot_bytes, slot_count and max_loads must be non-zero");
        }
        struct stat st;
        if (stat(path, &st) != 0) {
            return fail_code(APX_IO_OPEN, std::string("stat failed: ") + std::strerror(errno));
        }
        if (st.st_size <= 0) {
            return fail_code(APX_IO_OPEN, "file is empty");
        }

        SharedContext *sc = shared_context();
        if (sc->device == nil) return fail_code(APX_IO_UNAVAILABLE, "no Metal device");
        if (sc->queue == nil)
            return fail_nserror(APX_IO_OPEN, "newIOCommandQueueWithDescriptor", sc->queue_err);
        id<MTLDevice> dev = sc->device;

        NSError *err = nil;
        NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
        id<MTLIOFileHandle> fh = [dev newIOFileHandleWithURL:url error:&err];
        if (fh == nil) return fail_nserror(APX_IO_OPEN, "newIOFileHandleWithURL", err);

        {
            std::lock_guard<std::mutex> lock(sc->mu);
            if (!sc->selftest_done) {
                sc->selftest_done = true;
                sc->selftest_ok = io_queue_selftest(dev, sc->queue, fh,
                                                    static_cast<uint64_t>(st.st_size),
                                                    sc->selftest_msg);
            }
            if (!sc->selftest_ok) {
                return fail_code(APX_IO_OPEN, "MTLIOCommandQueue unusable: " + sc->selftest_msg);
            }
        }

        std::shared_ptr<Core> core = std::make_shared<Core>();
        core->device = dev;
        core->file_handle = fh;
        core->queue = sc->queue;
        core->file_len = static_cast<uint64_t>(st.st_size);
        core->slot_bytes = slot_bytes;
        core->slot_count = slot_count;
        core->max_loads = max_loads;
        core->slots.resize(slot_count);
        for (uint32_t i = 0; i < slot_count; i++) {
            Slot &s = core->slots[i];
            s.buffer = [dev newBufferWithLength:slot_bytes options:MTLResourceStorageModeShared];
            if (s.buffer == nil) return fail_code(APX_IO_OPEN, "slot buffer allocation failed");
            s.fill = [dev newSharedEvent];
            s.consume = [dev newSharedEvent];
            s.select = [dev newSharedEvent];
            if (s.fill == nil || s.consume == nil || s.select == nil) {
                return fail_code(APX_IO_OPEN, "shared event allocation failed");
            }
            s.cb = nil;
        }

        ApxEngine *eng = new ApxEngine();
        eng->core = core;
        *out_file_len = core->file_len;
        *out = static_cast<void *>(eng);
        return APX_IO_OK;
    }
}

void apx_io_engine_free(void *e) {
    apxio::ApxEngine *eng = static_cast<apxio::ApxEngine *>(e);
    if (eng == nullptr) return;
    std::shared_ptr<apxio::Core> core = eng->core;
    if (core) {
        {
            std::lock_guard<std::mutex> lock(core->mu);
            core->stop = true;
        }
        core->cv.notify_all();
        if (core->submitter.joinable()) core->submitter.join();
        std::unique_lock<std::mutex> lock(core->mu);
        core->cv.wait_for(lock, std::chrono::milliseconds(2000),
                          [&] { return core->drainable(); });
    }
    delete eng;
}

// ------------------------------------------------------------------ submit

int32_t apx_io_submit(void *e, const ApxIoExtent *extents, uintptr_t n, ApxIoLease *out) {
    @autoreleasepool {
        using namespace apxio;
        std::shared_ptr<Core> core = core_of(e);
        if (!core) return fail_code(APX_IO_CONFIG, "null engine");
        if (out == nullptr) return fail_code(APX_IO_CONFIG, "null lease output");
        if (n > 0 && extents == nullptr) return fail_code(APX_IO_CONFIG, "null extents");

        std::string why;
        // Obtain the command buffer first, with no lock held. If it were
        // obtained after the lease, a nil return would leave `leased` set with
        // no lease handed to the caller, and nothing would ever clear it.
        id<MTLIOCommandBuffer> cb = [core->queue commandBuffer];
        if (cb == nil) return fail_code(APX_IO_DEVICE, "io command buffer allocation failed");

        uint32_t slot = 0;
        uint64_t gen = 0;
        {
            std::unique_lock<std::mutex> lock(core->mu);
            if (core->sticky) return fail_code(APX_IO_DEVICE, core->sticky_msg);
            if (!validate_extents(*core, extents, n, why))
                return fail_code(APX_IO_INVALID_EXTENT, why);
            // Backpressure: block until a slot is allocatable.
            core->cv.wait(lock, [&] {
                for (std::size_t i = 0; i < core->slots.size(); i++)
                    if (core->allocatable(i)) return true;
                return false;
            });
            for (std::size_t i = 0; i < core->slots.size(); i++) {
                if (core->allocatable(i)) {
                    slot = static_cast<uint32_t>(i);
                    break;
                }
            }
            Slot &s = core->slots[slot];
            s.leased = true;
            s.generation += 1;
            s.committed = false;
            s.retired = false;
            s.has_status = false;
            s.status = MTLIOStatusPending;
            gen = s.generation;
            out->slot = slot;
            out->generation = gen;
        }

        std::lock_guard<std::mutex> lock(core->mu);
        return encode_into(core, cb, slot, gen, extents, n);
    }
}

// ------------------------------------------------------------------ status

int32_t apx_io_round_status(void *e, ApxIoLease l) {
    using namespace apxio;
    std::shared_ptr<Core> core = core_of(e);
    if (!core) return APX_IO_UNAVAILABLE;
    std::lock_guard<std::mutex> lock(core->mu);
    if (l.slot >= core->slot_count || core->slots[l.slot].generation != l.generation) {
        return APX_IO_CONFIG;
    }
    Slot &s = core->slots[l.slot];
    if (!s.retired) return 0;  // Pending
    if (s.status == MTLIOStatusComplete) return 1;
    if (s.status == MTLIOStatusCancelled) return 2;
    return 3;  // Failed
}

int32_t apx_io_lease_error(void *e, ApxIoLease l, const char **out_msg) {
    using namespace apxio;
    std::shared_ptr<Core> core = core_of(e);
    if (!core) return APX_IO_UNAVAILABLE;
    std::lock_guard<std::mutex> lock(core->mu);
    if (l.slot >= core->slot_count || core->slots[l.slot].generation != l.generation) {
        if (out_msg) *out_msg = "stale lease";
        return APX_IO_CONFIG;
    }
    Slot &s = core->slots[l.slot];
    if (!s.retired) return APX_IO_OK;  // no error yet
    if (s.status == MTLIOStatusError) {
        if (out_msg) *out_msg = s.status_msg.empty() ? "io command buffer error" : s.status_msg.c_str();
        return APX_IO_DEVICE;
    }
    if (s.status == MTLIOStatusCancelled) {
        if (out_msg) *out_msg = "io cancelled";
        return APX_IO_CANCELLED;
    }
    return APX_IO_OK;
}

int32_t apx_io_lease_wait(void *e, ApxIoLease l) {
    @autoreleasepool {
        using namespace apxio;
        std::shared_ptr<Core> core = core_of(e);
        if (!core) return fail_code(APX_IO_UNAVAILABLE, "null engine");
        std::unique_lock<std::mutex> lock(core->mu);
        if (l.slot >= core->slot_count || core->slots[l.slot].generation != l.generation) {
            return fail_code(APX_IO_CONFIG, "stale lease");
        }
        Slot &s = core->slots[l.slot];
        core->cv.wait(lock, [&] { return s.retired; });
        long st = s.status;
        std::string msg = s.status_msg;
        // The CPU wait is a consuming fate: it releases the slot, so the next
        // generation's IO (which waits consume[s] >= g) is not blocked.
        bump_event(s.consume, l.generation);
        s.leased = false;
        lock.unlock();
        core->cv.notify_all();
        if (st == MTLIOStatusComplete) return APX_IO_OK;
        if (st == MTLIOStatusCancelled) return fail_code(APX_IO_CANCELLED, "io cancelled");
        return fail_code(APX_IO_DEVICE, msg.empty() ? "io command buffer error" : msg);
    }
}

// ------------------------------------------------------------------ cancel

int32_t apx_io_cancel(void *e, ApxIoLease l, int32_t *out_reclaimed) {
    @autoreleasepool {
        using namespace apxio;
        std::shared_ptr<Core> core = core_of(e);
        if (!core) return fail_code(APX_IO_UNAVAILABLE, "null engine");
        std::lock_guard<std::mutex> lock(core->mu);
        if (l.slot >= core->slot_count || core->slots[l.slot].generation != l.generation) {
            if (out_reclaimed) *out_reclaimed = 1;
            return APX_IO_OK;  // already reclaimed
        }
        Slot &s = core->slots[l.slot];
        // Best-effort stop; the slot returns only once the status is no longer
        // Pending (here, once the completion handler fires).
        if (s.committed && !s.retired && s.cb != nil) [s.cb tryCancel];
        // A cancelled step must not be encoded by the submitter, which may not
        // have run yet.
        s.abandoned = true;
        // A queued entry whose selection command buffer was never committed
        // would pin the submitter's FIFO forever, so cancellation itself has to
        // release it: wake the wait, exactly as apx_io_source_abandon does.
        if (s.has_step) {
            bump_event(s.select, l.generation);
        }
        // CPU-signal both events so any encoded device wait resolves and the
        // next generation's IO is not blocked.
        bump_event(s.fill, l.generation);
        bump_event(s.consume, l.generation);
        s.leased = false;
        if (out_reclaimed) *out_reclaimed = s.retired ? 1 : 0;
        core->cv.notify_all();
        return APX_IO_OK;
    }
}

int32_t apx_io_reset(void *e) {
    @autoreleasepool {
        using namespace apxio;
        std::shared_ptr<Core> core = core_of(e);
        if (!core) return fail_code(APX_IO_UNAVAILABLE, "null engine");
        {
            std::unique_lock<std::mutex> lock(core->mu);
            core->cv.wait_for(lock, std::chrono::milliseconds(2000),
                              [&] { return core->drainable(); });
        }
        std::lock_guard<std::mutex> lock(core->mu);
        core->sticky = false;
        core->sticky_msg.clear();
        core->cv.notify_all();
        return APX_IO_OK;
    }
}

// --------------------------------------------------------------- slot + enc

void *apx_io_slot_buffer(void *e, uint32_t slot) {
    using namespace apxio;
    std::shared_ptr<Core> core = core_of(e);
    if (!core || slot >= core->slot_count) return nullptr;
    return (__bridge void *)core->slots[slot].buffer;
}

void apx_io_encode_wait(void *e, void *cb, ApxIoLease l) {
    using namespace apxio;
    std::shared_ptr<Core> core = core_of(e);
    if (!core || cb == nullptr) return;
    std::lock_guard<std::mutex> lock(core->mu);
    if (l.slot >= core->slot_count) return;
    id<MTLCommandBuffer> c = (__bridge id<MTLCommandBuffer>)cb;
    [c encodeWaitForEvent:core->slots[l.slot].fill value:l.generation];
}

void apx_io_encode_signal(void *e, void *cb, ApxIoLease l, int32_t consume) {
    using namespace apxio;
    std::shared_ptr<Core> core = core_of(e);
    if (!core || cb == nullptr) return;
    std::lock_guard<std::mutex> lock(core->mu);
    if (l.slot >= core->slot_count) return;
    Slot &s = core->slots[l.slot];
    id<MTLCommandBuffer> c = (__bridge id<MTLCommandBuffer>)cb;
    if (consume) {
        [c encodeSignalEvent:s.consume value:l.generation];
        // Signalling the release is the consuming fate: the ring may reuse the
        // slot subject to the on-device gate.
        s.leased = false;
        core->cv.notify_all();
    } else {
        [c encodeSignalEvent:s.fill value:l.generation];
    }
}

// ------------------------------------------------------------ device source

int32_t apx_io_bind_source(void *e, uint32_t capacity, uint64_t page_base, uint64_t page_bytes,
                           void **out) {
    @autoreleasepool {
        using namespace apxio;
        std::shared_ptr<Core> core = core_of(e);
        if (!core) return fail_code(APX_IO_UNAVAILABLE, "null engine");
        if (capacity == 0 || page_bytes == 0)
            return fail_code(APX_IO_CONFIG, "index_capacity and page_bytes must be non-zero");
        if (static_cast<uint64_t>(capacity) * page_bytes > core->slot_bytes)
            return fail_code(APX_IO_CONFIG, "index_capacity * page_bytes exceeds the slot");
        if (capacity > core->max_loads)
            return fail_code(APX_IO_CONFIG,
                             "index_capacity exceeds max_loads_per_batch: the device source and "
                             "the CPU path share one bound on loads per command buffer");
        {
            std::lock_guard<std::mutex> lock(core->mu);
            if (core->source_bound) return fail_code(APX_IO_CONFIG, "device source already bound");
        }
        std::vector<id<MTLBuffer>> index_buffers;
        index_buffers.reserve(core->slot_count);
        uint64_t index_bytes = static_cast<uint64_t>(capacity) * 8 + 8;
        for (uint32_t i = 0; i < core->slot_count; i++) {
            id<MTLBuffer> b = [core->device newBufferWithLength:index_bytes
                                                       options:MTLResourceStorageModeShared];
            if (b == nil) return fail_code(APX_IO_OPEN, "index buffer allocation failed");
            index_buffers.push_back(b);
        }
        {
            std::lock_guard<std::mutex> lock(core->mu);
            core->source_bound = true;
            core->index_capacity = capacity;
            core->page_base = page_base;
            core->page_bytes = page_bytes;
            core->index_buffers = index_buffers;
        }
        core->submitter = std::thread(submitter_loop, core);
        if (out) *out = e;
        return APX_IO_OK;
    }
}

int32_t apx_io_source_next_step(void *e, ApxIoStep *out) {
    @autoreleasepool {
        using namespace apxio;
        std::shared_ptr<Core> core = core_of(e);
        if (!core) return fail_code(APX_IO_UNAVAILABLE, "null engine");
        if (out == nullptr) return fail_code(APX_IO_CONFIG, "null step output");
        std::unique_lock<std::mutex> lock(core->mu);
        if (!core->source_bound) return fail_code(APX_IO_CONFIG, "device source not bound");
        if (core->sticky) return fail_code(APX_IO_DEVICE, core->sticky_msg);
        core->cv.wait(lock, [&] {
            for (std::size_t i = 0; i < core->slots.size(); i++)
                if (core->allocatable(i)) return true;
            return false;
        });
        uint32_t slot = 0;
        for (std::size_t i = 0; i < core->slots.size(); i++) {
            if (core->allocatable(i)) {
                slot = static_cast<uint32_t>(i);
                break;
            }
        }
        Slot &s = core->slots[slot];
        s.leased = true;
        s.has_step = true;
        s.abandoned = false;
        s.generation += 1;
        s.committed = false;
        s.retired = false;
        s.has_status = false;
        s.status = MTLIOStatusPending;
        core->pending.push_back(PendingStep{slot, s.generation});
        core->cv.notify_all();
        out->slot = slot;
        out->generation = s.generation;
        return APX_IO_OK;
    }
}

void *apx_io_source_index_buffer(void *e, uint32_t slot) {
    using namespace apxio;
    std::shared_ptr<Core> core = core_of(e);
    if (!core) return nullptr;
    std::lock_guard<std::mutex> lock(core->mu);
    if (!core->source_bound || slot >= core->index_buffers.size()) return nullptr;
    return (__bridge void *)core->index_buffers[slot];
}

void apx_io_source_encode_signal(void *e, void *cb, uint32_t slot, uint64_t generation) {
    using namespace apxio;
    std::shared_ptr<Core> core = core_of(e);
    if (!core || cb == nullptr) return;
    std::lock_guard<std::mutex> lock(core->mu);
    if (!core->source_bound || slot >= core->slots.size() ||
        core->slots[slot].generation != generation) {
        return;
    }
    id<MTLCommandBuffer> c = (__bridge id<MTLCommandBuffer>)cb;
    [c encodeSignalEvent:core->slots[slot].select value:generation];
}

void apx_io_source_abandon(void *e, uint32_t slot, uint64_t generation) {
    using namespace apxio;
    std::shared_ptr<Core> core = core_of(e);
    if (!core) return;
    // A step whose selection never ran still holds a queue entry the submitter
    // waits on; marking it abandoned stops the submitter from encoding a batch
    // from a stale index buffer, and bumping the slot's select event to its
    // generation releases that wait so later steps are not stalled behind it.
    std::lock_guard<std::mutex> lock(core->mu);
    if (!core->source_bound || slot >= core->slots.size() ||
        core->slots[slot].generation != generation) {
        return;
    }
    Slot &s = core->slots[slot];
    s.abandoned = true;
    bump_event(s.select, generation);
}

// ----------------------------------------------------------- bench helpers

void *apx_io_gpu_queue_new(void *e) {
    @autoreleasepool {
        using namespace apxio;
        std::shared_ptr<Core> core = core_of(e);
        if (!core) return nullptr;
        id<MTLCommandQueue> q = [core->device newCommandQueue];
        return (__bridge_retained void *)q;
    }
}

void *apx_io_cmdbuf_new(void *q) {
    @autoreleasepool {
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)q;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        return (__bridge_retained void *)cb;
    }
}

void apx_io_cmdbuf_commit(void *cb) {
    @autoreleasepool {
        id<MTLCommandBuffer> c = (__bridge id<MTLCommandBuffer>)cb;
        [c commit];
    }
}

void apx_io_cmdbuf_wait(void *cb) {
    @autoreleasepool {
        id<MTLCommandBuffer> c = (__bridge id<MTLCommandBuffer>)cb;
        [c waitUntilCompleted];
    }
}

int32_t apx_io_compile_msl(void *e, const char *src, const char *f, void **out) {
    @autoreleasepool {
        using namespace apxio;
        std::shared_ptr<Core> core = core_of(e);
        if (!core) return fail_code(APX_IO_UNAVAILABLE, "null engine");
        if (src == nullptr || f == nullptr || out == nullptr)
            return fail_code(APX_IO_CONFIG, "null argument to compile_msl");
        NSError *err = nil;
        id<MTLLibrary> lib = [core->device newLibraryWithSource:[NSString stringWithUTF8String:src]
                                                        options:nil
                                                          error:&err];
        if (lib == nil) return fail_nserror(APX_IO_OPEN, "newLibraryWithSource", err);
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:f]];
        if (fn == nil) return fail_code(APX_IO_OPEN, "MSL function not found");
        id<MTLComputePipelineState> pipe = [core->device newComputePipelineStateWithFunction:fn
                                                                                       error:&err];
        if (pipe == nil) return fail_nserror(APX_IO_OPEN, "newComputePipelineState", err);
        *out = (__bridge_retained void *)pipe;
        return APX_IO_OK;
    }
}

void *apx_io_buffer_new(void *e, uint64_t bytes) {
    @autoreleasepool {
        using namespace apxio;
        std::shared_ptr<Core> core = core_of(e);
        if (!core || bytes == 0) return nullptr;
        id<MTLBuffer> b = [core->device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        return (__bridge_retained void *)b;
    }
}

const uint8_t *apx_io_buffer_contents(void *b) {
    if (b == nullptr) return nullptr;
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)b;
    return static_cast<const uint8_t *>([buf contents]);
}

void apx_io_release(void *obj) {
    if (obj == nullptr) return;
    id o = (__bridge_transfer id)obj;
    (void)o;
}

void apx_io_dispatch(void *cb, void *pipe, void **buffers, uint32_t n_buffers,
                     const uint32_t *scalars, uint32_t n_scalars, uint64_t gx, uint64_t gy,
                     uint64_t gz, uint64_t tx, uint64_t ty, uint64_t tz) {
    @autoreleasepool {
        id<MTLCommandBuffer> c = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLComputePipelineState> p = (__bridge id<MTLComputePipelineState>)pipe;
        id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
        [e setComputePipelineState:p];
        for (uint32_t i = 0; i < n_buffers; i++) {
            id<MTLBuffer> b = (__bridge id<MTLBuffer>)buffers[i];
            [e setBuffer:b offset:0 atIndex:i];
        }
        for (uint32_t i = 0; i < n_scalars; i++) {
            [e setBytes:&scalars[i] length:sizeof(uint32_t) atIndex:n_buffers + i];
        }
        [e dispatchThreads:MTLSizeMake(gx, gy, gz)
            threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
        [e endEncoding];
    }
}

const char *apx_io_error(void) { return apxio::g_error.c_str(); }

double apx_io_raw_read(void *e, void *buffer, uint64_t dst_offset, uint64_t file_offset,
                       uint64_t len) {
    @autoreleasepool {
        using namespace apxio;
        std::shared_ptr<Core> core = core_of(e);
        if (!core || buffer == nullptr) return -1.0;
        id<MTLBuffer> b = (__bridge id<MTLBuffer>)buffer;
        id<MTLIOCommandBuffer> cb = [core->queue commandBuffer];
        if (cb == nil) return -1.0;
        auto t0 = std::chrono::steady_clock::now();
        [cb loadBuffer:b
                 offset:dst_offset
                   size:len
           sourceHandle:core->file_handle
     sourceHandleOffset:file_offset];
        [cb commit];
        [cb waitUntilCompleted];
        auto t1 = std::chrono::steady_clock::now();
        if ((long)[cb status] != MTLIOStatusComplete) return -1.0;
        return std::chrono::duration<double>(t1 - t0).count();
    }
}
