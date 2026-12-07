#ifndef JEMALLOC_INTERNAL_HPA_TRACE_H
#define JEMALLOC_INTERNAL_HPA_TRACE_H

#include "jemalloc/internal/jemalloc_preamble.h"
#include "jemalloc/internal/hpa.h"
#include "jemalloc/internal/tsd_types.h"

/*
 * Experimental HPA tracing for the test/stress/pa microbenchmark.  When
 * opt.experimental_hpa_trace_prefix is set, every pageslab allocation and
 * deallocation (where the jemalloc:hpa_alloc and hpa_dalloc USDT probes fire)
 * is appended to <prefix>.<pid>.csv in the "hpa" input format of
 * pa_data_preprocessor: shard_ind,addr,nsecs,probe,size.
 *
 * shard_ind is assigned in order of each shard's first traced event, since
 * hpa_shard_t.ind is not unique once HPA shard sets are in use.
 */
#define HPA_TRACE_PREFIX_LEN (PATH_MAX + 1)
/* hpa_shard_t.trace_ind of a shard that hasn't been traced yet. */
#define HPA_TRACE_IND_UNSET UINT_MAX

extern char opt_experimental_hpa_trace_prefix[HPA_TRACE_PREFIX_LEN];
extern bool hpa_trace_enabled;

bool hpa_trace_boot(void);
void hpa_trace_record(
    tsdn_t *tsdn, hpa_shard_t *shard, void *addr, size_t size, bool alloc);
void hpa_trace_flush(tsdn_t *tsdn);
void hpa_trace_prefork(tsdn_t *tsdn);
void hpa_trace_postfork_parent(tsdn_t *tsdn);
void hpa_trace_postfork_child(tsdn_t *tsdn);

static inline void
hpa_trace_alloc(tsdn_t *tsdn, hpa_shard_t *shard, void *addr, size_t size) {
	if (unlikely(hpa_trace_enabled)) {
		hpa_trace_record(tsdn, shard, addr, size, /* alloc */ true);
	}
}

static inline void
hpa_trace_dalloc(tsdn_t *tsdn, hpa_shard_t *shard, void *addr, size_t size) {
	if (unlikely(hpa_trace_enabled)) {
		hpa_trace_record(tsdn, shard, addr, size, /* alloc */ false);
	}
}

#endif /* JEMALLOC_INTERNAL_HPA_TRACE_H */
