#ifndef JEMALLOC_INTERNAL_HPA_CENTRAL_H
#define JEMALLOC_INTERNAL_HPA_CENTRAL_H

#include "jemalloc/internal/jemalloc_preamble.h"
#include "jemalloc/internal/atomic.h"
#include "jemalloc/internal/base.h"
#include "jemalloc/internal/fb.h"
#include "jemalloc/internal/hpa_hooks.h"
#include "jemalloc/internal/hpdata.h"
#include "jemalloc/internal/mutex.h"
#include "jemalloc/internal/ql.h"
#include "jemalloc/internal/tsd_types.h"

#if LG_HUGEPAGE > 30
#	define LG_HPA_CHUNK LG_HUGEPAGE
#else
#	define LG_HPA_CHUNK 30
#endif

#if LG_HPA_CHUNK >= (1 << (LG_SIZEOF_PTR + 3))
#	error "HPA chunk size does not fit in a pointer"
#endif

#define HPA_CHUNK_SIZE ((size_t)1 << LG_HPA_CHUNK)
#define HPA_CHUNK_NSLOTS (ZU(1) << (LG_HPA_CHUNK - LG_HUGEPAGE))

typedef struct hpa_chunk_s hpa_chunk_t;

typedef struct hpa_central_stats_s hpa_central_stats_t;
struct hpa_central_stats_s {
	/* Gauges, in chunks or hugepages. */
	size_t nchunks;
	size_t nspare;
	size_t nactive;
	/* Slots held by the pool, clean or dirty. */
	size_t nfree;
	/* Pooled slots that still have touched pages, and those pages. */
	size_t ndirty;
	size_t ndirty_huge;
	size_t ndirty_pages;
	/* Monotonic event counters. */
	uint64_t nchunk_maps;
	uint64_t nchunk_unmaps;
	/* Chunk mappings that missed alignment and needed remap-and-trim. */
	uint64_t nchunk_align_misses;
	uint64_t nextracts;
	uint64_t nreuses;
	uint64_t nreuses_dirty;
	uint64_t nreuses_dirty_huge;
	uint64_t ndallocs;
	uint64_t ndalloc_purges;
	uint64_t ndalloc_dirty;
	uint64_t ndirty_purges;
};

typedef struct hpa_central_s hpa_central_t;
struct hpa_central_s {
	/*
	 * When true, pageslabs are pooled in 1GiB chunks shared across all
	 * shards; when false, the central carves hugepages out of a private
	 * eden with no cross-shard reuse.  Set once at init.
	 */
	bool use_pool;
	/*
	 * Eden for the non-pooled mode: either NULL (if empty), or some
	 * integer multiple of a hugepage-aligned number of hugepages carved
	 * off one at a time.  Guarded by grow_mtx.
	 */
	void  *eden;
	size_t eden_len;
	/* Serializes mappings, without blocking extracts from existing chunks. */
	malloc_mutex_t grow_mtx;
	/* Guards chunks, descriptors, the spare chunk, dirty lists, and stats. */
	malloc_mutex_t mtx;
	ql_head(hpa_chunk_t) chunks;
	hpa_chunk_t *spare;
	ql_head(hpa_chunk_t) free_descs;
	/*
	 * Empty slots returned without being purged, most recently returned
	 * first.  Zero dirty_max disables them.
	 */
	hpdata_empty_list_t dirty_huge;
	hpdata_empty_list_t dirty_nonhuge;
	size_t              dirty_max;
	hpa_central_stats_t stats;
	/* Source for metadata. */
	base_t *base;

	/*
	 * Monotonic pageslab age shared across all HPA shards backed by this
	 * central.
	 */
	atomic_zu_t age_counter;

	/* The HPA hooks. */
	hpa_hooks_t hooks;
};

static inline uint64_t
hpa_central_age_next(hpa_central_t *central) {
	return (uint64_t)atomic_fetch_add_zu(
	    &central->age_counter, 1, ATOMIC_RELAXED);
}

bool hpa_central_init(hpa_central_t *central, base_t *base,
    const hpa_hooks_t *hooks, size_t dirty_max, bool use_pool);

hpdata_t *hpa_central_extract(tsdn_t *tsdn, hpa_central_t *central, size_t size,
    uint64_t age, bool hugify_eager, bool *oom, bool *r_dirty);
void hpa_central_dalloc(tsdn_t *tsdn, hpa_central_t *central, hpdata_t *ps);

void hpa_central_stats_read(
    tsdn_t *tsdn, hpa_central_t *central, hpa_central_stats_t *stats);

void hpa_central_prefork(tsdn_t *tsdn, hpa_central_t *central);
void hpa_central_postfork_parent(tsdn_t *tsdn, hpa_central_t *central);
void hpa_central_postfork_child(tsdn_t *tsdn, hpa_central_t *central);

#endif /* JEMALLOC_INTERNAL_HPA_CENTRAL_H */
