#include "jemalloc/internal/jemalloc_preamble.h"

#include "jemalloc/internal/hpa_trace.h"
#include "jemalloc/internal/jemalloc_internal_externs.h"
#include "jemalloc/internal/malloc_io.h"
#include "jemalloc/internal/mutex.h"
#include "jemalloc/internal/nstime.h"
#include "jemalloc/internal/os/file.h"
#include "jemalloc/internal/os/process.h"
#include "jemalloc/internal/tsd.h"
#include "jemalloc/internal/witness.h"

#define HPA_TRACE_BUF_SIZE ((size_t)1 << 20)
/* Longer than any formatted event. */
#define HPA_TRACE_LINE_MAX 128
/* Flush at least this often, so that a killed process loses little. */
#define HPA_TRACE_FLUSH_NS ((uint64_t)1000 * 1000 * 1000)

char opt_experimental_hpa_trace_prefix[HPA_TRACE_PREFIX_LEN] = "";
bool hpa_trace_enabled = false;

/* Everything below is guarded by hpa_trace_mtx. */
static malloc_mutex_t hpa_trace_mtx;
static int            hpa_trace_fd = -1;
/* Set once opening or writing the trace file fails; tracing then stops. */
static bool     hpa_trace_failed = false;
static unsigned hpa_trace_next_ind = 0;
static uint64_t hpa_trace_last_flush_ns = 0;
static size_t   hpa_trace_buf_len = 0;
static char     hpa_trace_buf[HPA_TRACE_BUF_SIZE];
static char     hpa_trace_filename[HPA_TRACE_PREFIX_LEN + 32];

static uint64_t
hpa_trace_now_ns(void) {
#ifdef JEMALLOC_HAVE_CLOCK_MONOTONIC
	/* Not os_time_get(): its coarse clock is too blunt for replay. */
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (uint64_t)ts.tv_sec * 1000 * 1000 * 1000 + (uint64_t)ts.tv_nsec;
#else
	nstime_t now;
	nstime_init_update(&now);
	return nstime_ns(&now);
#endif
}

static void
hpa_trace_write_locked(tsdn_t *tsdn, const char *buf, size_t len) {
	malloc_mutex_assert_owner(tsdn, &hpa_trace_mtx);
	if (os_file_write(hpa_trace_fd, buf, len) < 0) {
		malloc_printf(
		    "<jemalloc>: write() to HPA trace file \"%s\" "
		    "failed with %d; tracing stopped\n",
		    hpa_trace_filename, errno);
		hpa_trace_failed = true;
	}
}

static void
hpa_trace_flush_locked(tsdn_t *tsdn, uint64_t now_ns) {
	if (hpa_trace_buf_len > 0) {
		hpa_trace_write_locked(tsdn, hpa_trace_buf, hpa_trace_buf_len);
	}
	hpa_trace_buf_len = 0;
	hpa_trace_last_flush_ns = now_ns;
}

static bool
hpa_trace_open_locked(tsdn_t *tsdn) {
	malloc_mutex_assert_owner(tsdn, &hpa_trace_mtx);
	assert(hpa_trace_fd == -1);
	malloc_snprintf(hpa_trace_filename, sizeof(hpa_trace_filename),
	    "%s.%d.csv", opt_experimental_hpa_trace_prefix, os_process_id());
	hpa_trace_fd = creat(hpa_trace_filename, 0644);
	if (hpa_trace_fd == -1) {
		malloc_printf(
		    "<jemalloc>: creat() for HPA trace file \"%s\" failed with "
		    "%d\n",
		    hpa_trace_filename, errno);
		if (opt_abort) {
			abort();
		}
		hpa_trace_failed = true;
		return true;
	}
	/*
	 * pa_data_preprocessor skips the first line as a header.  Write it
	 * right away: a process that ends in _exit() never flushes its buffer.
	 */
	static const char header[] = "shard_ind,addr,nsecs,probe,size\n";
	hpa_trace_write_locked(tsdn, header, sizeof(header) - 1);
	return hpa_trace_failed;
}

void
hpa_trace_record(
    tsdn_t *tsdn, hpa_shard_t *shard, void *addr, size_t size, bool alloc) {
	malloc_mutex_lock(tsdn, &hpa_trace_mtx);
	if (hpa_trace_failed
	    || (hpa_trace_fd == -1 && hpa_trace_open_locked(tsdn))) {
		malloc_mutex_unlock(tsdn, &hpa_trace_mtx);
		return;
	}
	if (shard->trace_ind == HPA_TRACE_IND_UNSET) {
		shard->trace_ind = hpa_trace_next_ind++;
	}
	/* Read the clock under the mutex, so that the file is in time order. */
	uint64_t now_ns = hpa_trace_now_ns();
	if (HPA_TRACE_BUF_SIZE - hpa_trace_buf_len < HPA_TRACE_LINE_MAX) {
		hpa_trace_flush_locked(tsdn, now_ns);
	}
	hpa_trace_buf_len += malloc_snprintf(&hpa_trace_buf[hpa_trace_buf_len],
	    HPA_TRACE_BUF_SIZE - hpa_trace_buf_len,
	    "%u,%zu,%" FMTu64 ",%s,%zu\n", shard->trace_ind,
	    (size_t)(uintptr_t)addr, now_ns, alloc ? "hpa_alloc" : "hpa_dalloc",
	    size);
	if (now_ns - hpa_trace_last_flush_ns >= HPA_TRACE_FLUSH_NS) {
		hpa_trace_flush_locked(tsdn, now_ns);
	}
	malloc_mutex_unlock(tsdn, &hpa_trace_mtx);
}

void
hpa_trace_flush(tsdn_t *tsdn) {
	if (!hpa_trace_enabled) {
		return;
	}
	malloc_mutex_lock(tsdn, &hpa_trace_mtx);
	if (!hpa_trace_failed) {
		hpa_trace_flush_locked(tsdn, hpa_trace_now_ns());
	}
	malloc_mutex_unlock(tsdn, &hpa_trace_mtx);
}

static void
hpa_trace_atexit(void) {
	hpa_trace_flush(tsdn_fetch());
}

bool
hpa_trace_boot(void) {
	if (opt_experimental_hpa_trace_prefix[0] == '\0' || !opt_hpa) {
		return false;
	}
	if (malloc_mutex_init(&hpa_trace_mtx, "hpa_trace", WITNESS_RANK_LEAF,
	        malloc_mutex_rank_exclusive)) {
		return true;
	}
	if (atexit(hpa_trace_atexit) != 0) {
		malloc_write("<jemalloc>: Error in atexit()\n");
		if (opt_abort) {
			abort();
		}
	}
	hpa_trace_enabled = true;
	return false;
}

void
hpa_trace_prefork(tsdn_t *tsdn) {
	if (!hpa_trace_enabled) {
		return;
	}
	malloc_mutex_prefork(tsdn, &hpa_trace_mtx);
	/* Leave nothing buffered for the child to write out again. */
	if (!hpa_trace_failed) {
		hpa_trace_flush_locked(tsdn, hpa_trace_now_ns());
	}
}

void
hpa_trace_postfork_parent(tsdn_t *tsdn) {
	if (!hpa_trace_enabled) {
		return;
	}
	malloc_mutex_postfork_parent(tsdn, &hpa_trace_mtx);
}

void
hpa_trace_postfork_child(tsdn_t *tsdn) {
	if (!hpa_trace_enabled) {
		return;
	}
	/* The child traces to a file of its own, named after its pid. */
	if (hpa_trace_fd != -1) {
		close(hpa_trace_fd);
		hpa_trace_fd = -1;
	}
	malloc_mutex_postfork_child(tsdn, &hpa_trace_mtx);
}
