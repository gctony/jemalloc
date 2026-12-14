#include "test/jemalloc_test.h"

#include "test/hpa.h"

#include "jemalloc/internal/hpa.h"
#include "jemalloc/internal/hpa_central.h"
#include "jemalloc/internal/witness.h"

#define HPA_TEST_ARENA_IND 125
#define HPA_TEST_EDEN_SIZE (128 * HUGEPAGE)

static bool hpa_test_map_fail;
static unsigned hpa_test_map_calls;
static unsigned hpa_test_unmap_calls;
static unsigned hpa_test_hugify_calls;
static void *hpa_test_last_map;
static size_t hpa_test_last_map_size;
static void *hpa_test_last_unmap;
static size_t hpa_test_last_unmap_size;
static void *hpa_test_last_hugify;
static size_t hpa_test_last_hugify_size;

static void
hpa_test_hooks_reset(void) {
	hpa_test_map_fail = false;
	hpa_test_map_calls = 0;
	hpa_test_unmap_calls = 0;
	hpa_test_hugify_calls = 0;
	hpa_test_last_map = NULL;
	hpa_test_last_map_size = 0;
	hpa_test_last_unmap = NULL;
	hpa_test_last_unmap_size = 0;
	hpa_test_last_hugify = NULL;
	hpa_test_last_hugify_size = 0;
}

static void *
hpa_test_map(size_t size) {
	hpa_test_map_calls++;
	hpa_test_last_map_size = size;
	if (hpa_test_map_fail) {
		hpa_test_last_map = NULL;
		return NULL;
	}
	bool commit = true;
	void *ret = pages_map(NULL, size, HUGEPAGE, &commit);
	assert_true(commit, "HPA test mappings should be committed");
	hpa_test_last_map = ret;
	return ret;
}

static void
hpa_test_unmap(void *ptr, size_t size) {
	hpa_test_unmap_calls++;
	hpa_test_last_unmap = ptr;
	hpa_test_last_unmap_size = size;
	pages_unmap(ptr, size);
}

static void
hpa_test_purge(void *ptr, size_t size) {
}

static bool
hpa_test_hugify(void *ptr, size_t size, bool sync) {
	hpa_test_hugify_calls++;
	hpa_test_last_hugify = ptr;
	hpa_test_last_hugify_size = size;
	return false;
}

static void
hpa_test_dehugify(void *ptr, size_t size) {
}

static void
hpa_test_curtime(nstime_t *r_time, bool first_reading) {
	nstime_init(r_time, 0);
}

static uint64_t
hpa_test_ms_since(nstime_t *r_time) {
	return 0;
}

static bool
hpa_test_vectorized_purge(void *vec, size_t vlen, size_t nbytes) {
	return true;
}

static hpa_hooks_t hpa_test_hooks = {
	hpa_test_map,
	hpa_test_unmap,
	hpa_test_purge,
	hpa_test_hugify,
	hpa_test_dehugify,
	hpa_test_curtime,
	hpa_test_ms_since,
	hpa_test_vectorized_purge
};

static bool hpa_base_fail_after_new;
static unsigned hpa_base_alloc_calls;

static void
hpa_base_hooks_reset(void) {
	hpa_base_fail_after_new = false;
	hpa_base_alloc_calls = 0;
}

static void *
hpa_base_alloc(extent_hooks_t *extent_hooks, void *new_addr, size_t size,
    size_t alignment, bool *zero, bool *commit, unsigned arena_ind) {
	if (hpa_base_fail_after_new && hpa_base_alloc_calls > 0) {
		hpa_base_alloc_calls++;
		return NULL;
	}
	hpa_base_alloc_calls++;
	return pages_map(new_addr, size, alignment, commit);
}

static bool
hpa_base_dalloc(extent_hooks_t *extent_hooks, void *addr, size_t size,
    bool committed, unsigned arena_ind) {
	pages_unmap(addr, size);
	return false;
}

static void
hpa_base_destroy(extent_hooks_t *extent_hooks, void *addr, size_t size,
    bool committed, unsigned arena_ind) {
	pages_unmap(addr, size);
}

static extent_hooks_t hpa_base_hooks = {
	hpa_base_alloc,
	hpa_base_dalloc,
	hpa_base_destroy,
	NULL, /* commit */
	NULL, /* decommit */
	NULL, /* purge_lazy */
	NULL, /* purge_forced */
	NULL, /* split */
	NULL  /* merge */
};

static hpdata_t *
hpa_central_extract_with_lock(hpa_central_t *central, malloc_mutex_t *mtx,
    uint64_t age, bool hugify_eager, bool *oom) {
	tsdn_t *tsdn = tsdn_fetch();
	bool dirty;
	malloc_mutex_lock(tsdn, mtx);
	hpdata_t *ret = hpa_central_extract(tsdn, central, PAGE, age,
	    hugify_eager, oom, &dirty);
	malloc_mutex_unlock(tsdn, mtx);
	(void)dirty;
	return ret;
}

static hpdata_t *
hpa_central_extract_with_lock_dirty(hpa_central_t *central,
    malloc_mutex_t *mtx, uint64_t age, bool hugify_eager, bool *oom,
    bool *r_dirty) {
	tsdn_t *tsdn = tsdn_fetch();
	malloc_mutex_lock(tsdn, mtx);
	hpdata_t *ret = hpa_central_extract(tsdn, central, PAGE, age,
	    hugify_eager, oom, r_dirty);
	malloc_mutex_unlock(tsdn, mtx);
	return ret;
}

static void hpa_pool_test_touch(hpdata_t *ps, size_t npages);

static void
hpa_test_shard_grow_mtx_init(malloc_mutex_t *mtx) {
	assert_false(malloc_mutex_init(mtx, "hpa_test_shard_grow",
	    WITNESS_RANK_HPA_SHARD_GROW, malloc_mutex_rank_exclusive),
	    "Unexpected mutex initialization failure");
}

TEST_BEGIN(test_hpa_central_extract_eden) {
	test_skip_if(!hpa_supported() || hpa_hugepage_size_exceeds_limit());
	hpa_test_hooks_reset();

	tsdn_t *tsdn = tsdn_fetch();
	base_t *base = base_new(tsdn, HPA_TEST_ARENA_IND,
	    &ehooks_default_extent_hooks, /* metadata_use_hooks */ true);
	assert_ptr_not_null(base, "Unexpected base_new failure");

	hpa_central_t central;
	assert_false(hpa_central_init(&central, base, &hpa_test_hooks,
	        /* dirty_max */ 0, /* use_pool */ false),
	    "Unexpected hpa_central_init failure");
	malloc_mutex_t shard_grow_mtx;
	hpa_test_shard_grow_mtx_init(&shard_grow_mtx);

	void *eden = NULL;
	for (unsigned i = 0; i < 128; i++) {
		bool oom = true;
		hpdata_t *ps = hpa_central_extract_with_lock(&central,
		    &shard_grow_mtx, 1000 + i, /* hugify_eager */ true, &oom);
		expect_false(oom, "Unexpected HPA central OOM");
		expect_ptr_not_null(ps, "Unexpected HPA central extraction failure");
		if (i == 0) {
			eden = hpa_test_last_map;
			expect_u_eq(1, hpa_test_map_calls,
			    "First extraction should map eden");
			expect_zu_eq(HPA_TEST_EDEN_SIZE, hpa_test_last_map_size,
			    "Unexpected eden mapping size");
			expect_u_eq(1, hpa_test_hugify_calls,
			    "Eager extraction should hugify the whole eden");
			expect_ptr_eq(eden, hpa_test_last_hugify,
			    "Hugify should apply to eden");
			expect_zu_eq(HPA_TEST_EDEN_SIZE,
			    hpa_test_last_hugify_size,
			    "Hugify should cover the whole eden");
		}
		expect_ptr_eq((void *)((byte_t *)eden + i * HUGEPAGE),
		    hpdata_addr_get(ps), "Unexpected extracted pageslab addr");
		expect_u64_eq(1000 + i, hpdata_age_get(ps),
		    "Unexpected hpdata age");
		expect_true(hpdata_huge_get(ps),
		    "Eager extraction should mark hpdata huge");
	}

	expect_ptr_null(central.eden, "Exact final extraction should empty eden");
	expect_zu_eq(0, central.eden_len,
	    "Exact final extraction should clear eden length");
	expect_u_eq(1, hpa_test_map_calls,
	    "All pageslabs should come from one eden mapping");
	expect_u_eq(0, hpa_test_unmap_calls,
	    "Successful extraction should not unmap eden");

	pages_unmap(eden, HPA_TEST_EDEN_SIZE);
	base_delete(tsdn, base);
}
TEST_END

TEST_BEGIN(test_hpa_central_failure_paths) {
	test_skip_if(!hpa_supported() || hpa_hugepage_size_exceeds_limit());
	hpa_test_hooks_reset();

	tsdn_t *tsdn = tsdn_fetch();
	base_t *base = base_new(tsdn, HPA_TEST_ARENA_IND + 1,
	    &ehooks_default_extent_hooks, /* metadata_use_hooks */ true);
	assert_ptr_not_null(base, "Unexpected base_new failure");
	hpa_central_t central;
	assert_false(hpa_central_init(&central, base, &hpa_test_hooks,
	        /* dirty_max */ 0, /* use_pool */ false),
	    "Unexpected hpa_central_init failure");
	malloc_mutex_t shard_grow_mtx;
	hpa_test_shard_grow_mtx_init(&shard_grow_mtx);

	hpa_test_map_fail = true;
	bool oom = false;
	hpdata_t *ps = hpa_central_extract_with_lock(&central,
	    &shard_grow_mtx, 1, /* hugify_eager */ false, &oom);
	expect_ptr_null(ps, "Map failure should not return hpdata");
	expect_true(oom, "Map failure should report OOM");
	expect_u_eq(1, hpa_test_map_calls, "Expected one map attempt");
	expect_u_eq(0, hpa_test_unmap_calls,
	    "Map failure should not call unmap");
	base_delete(tsdn, base);

	hpa_base_hooks_reset();
	hpa_test_hooks_reset();
	base = base_new(tsdn, HPA_TEST_ARENA_IND + 2, &hpa_base_hooks,
	    /* metadata_use_hooks */ true);
	assert_ptr_not_null(base, "Unexpected base_new failure");
	hpa_base_fail_after_new = true;
	while (base_alloc(tsdn, base, sizeof(hpdata_t), CACHELINE) != NULL) {
	}

	assert_false(hpa_central_init(&central, base, &hpa_test_hooks,
	        /* dirty_max */ 0, /* use_pool */ false),
	    "Unexpected hpa_central_init failure");
	malloc_mutex_t shard_grow_mtx2;
	hpa_test_shard_grow_mtx_init(&shard_grow_mtx2);
	oom = false;
	ps = hpa_central_extract_with_lock(&central, &shard_grow_mtx2, 2,
	    /* hugify_eager */ false, &oom);
	expect_ptr_null(ps, "Metadata OOM should not return hpdata");
	expect_true(oom, "Metadata allocation failure should report OOM");
	expect_u_eq(1, hpa_test_map_calls,
	    "Metadata OOM should happen after mapping eden once");
	expect_u_eq(1, hpa_test_unmap_calls,
	    "Metadata OOM should unmap the freshly mapped eden");
	expect_ptr_eq(hpa_test_last_map, hpa_test_last_unmap,
	    "Metadata OOM should unmap the eden it just mapped");
	expect_zu_eq(HPA_TEST_EDEN_SIZE, hpa_test_last_unmap_size,
	    "Metadata OOM should unmap the full eden");
	base_delete(tsdn, base);
}
TEST_END

/*
 * Pool-mode tests below use scripted hook addresses (never touched); the
 * eden tests above use real mappings.  The harnesses are kept separate.
 */
#define HPA_POOL_TEST_MAX_CALLS 16

static bool hpa_pool_test_map_fail;
static unsigned hpa_pool_test_map_calls;
static unsigned hpa_pool_test_unmap_calls;
static unsigned hpa_pool_test_purge_calls;
static unsigned hpa_pool_test_hugify_calls;
static void    *hpa_pool_test_last_purge;
static size_t   hpa_pool_test_last_purge_size;
static void    *hpa_pool_test_map_results[HPA_POOL_TEST_MAX_CALLS];
static void    *hpa_pool_test_unmap_addrs[HPA_POOL_TEST_MAX_CALLS];
static size_t   hpa_pool_test_unmap_sizes[HPA_POOL_TEST_MAX_CALLS];
static void    *hpa_pool_test_last_hugify;
static size_t   hpa_pool_test_last_hugify_size;

static void
hpa_pool_test_hooks_reset(void) {
	hpa_pool_test_map_fail = false;
	hpa_pool_test_map_calls = 0;
	hpa_pool_test_unmap_calls = 0;
	hpa_pool_test_purge_calls = 0;
	hpa_pool_test_hugify_calls = 0;
	hpa_pool_test_last_purge = NULL;
	hpa_pool_test_last_purge_size = 0;
	memset(hpa_pool_test_map_results, 0,
	    sizeof(hpa_pool_test_map_results));
	memset(hpa_pool_test_unmap_addrs, 0,
	    sizeof(hpa_pool_test_unmap_addrs));
	memset(hpa_pool_test_unmap_sizes, 0,
	    sizeof(hpa_pool_test_unmap_sizes));
	hpa_pool_test_last_hugify = NULL;
	hpa_pool_test_last_hugify_size = 0;
}

static void
hpa_pool_test_map_result(unsigned ind, uintptr_t addr) {
	assert_u_lt(ind, HPA_POOL_TEST_MAX_CALLS,
	    "Too many scripted map results");
	hpa_pool_test_map_results[ind] = (void *)addr;
}

static void *
hpa_pool_test_map(size_t size) {
	unsigned ind = hpa_pool_test_map_calls++;
	assert_u_lt(ind, HPA_POOL_TEST_MAX_CALLS, "Too many map calls");
	if (hpa_pool_test_map_fail) {
		return NULL;
	}
	void *ret = hpa_pool_test_map_results[ind];
	assert_ptr_not_null(ret, "Missing scripted map result");
	return ret;
}

static void
hpa_pool_test_unmap(void *ptr, size_t size) {
	unsigned ind = hpa_pool_test_unmap_calls++;
	assert_u_lt(ind, HPA_POOL_TEST_MAX_CALLS, "Too many unmap calls");
	hpa_pool_test_unmap_addrs[ind] = ptr;
	hpa_pool_test_unmap_sizes[ind] = size;
}

static void
hpa_pool_test_purge(void *ptr, size_t size) {
	hpa_pool_test_purge_calls++;
	hpa_pool_test_last_purge = ptr;
	hpa_pool_test_last_purge_size = size;
}

static bool
hpa_pool_test_hugify(void *ptr, size_t size, bool sync) {
	hpa_pool_test_hugify_calls++;
	hpa_pool_test_last_hugify = ptr;
	hpa_pool_test_last_hugify_size = size;
	return false;
}

static void
hpa_pool_test_dehugify(void *ptr, size_t size) {
}

static void
hpa_pool_test_curtime(nstime_t *r_time, bool first_reading) {
	nstime_init(r_time, 0);
}

static uint64_t
hpa_pool_test_ms_since(nstime_t *r_time) {
	return 0;
}

static bool
hpa_pool_test_vectorized_purge(void *vec, size_t vlen, size_t nbytes) {
	return true;
}

static hpa_hooks_t hpa_pool_test_hooks = {
	hpa_pool_test_map,
	hpa_pool_test_unmap,
	hpa_pool_test_purge,
	hpa_pool_test_hugify,
	hpa_pool_test_dehugify,
	hpa_pool_test_curtime,
	hpa_pool_test_ms_since,
	hpa_pool_test_vectorized_purge
};

static hpa_central_stats_t
hpa_pool_test_stats(hpa_central_t *central) {
	uint64_t epoch = 1;
	assert_d_eq(mallctl("epoch", NULL, NULL, (void *)&epoch,
	    sizeof(epoch)), 0, "Unexpected mallctl failure");
	hpa_central_stats_t stats;
	hpa_central_stats_read(tsdn_fetch(), central, &stats);
	return stats;
}

static base_t *
hpa_pool_test_central_init(hpa_central_t *central, malloc_mutex_t *grow_mtx,
    unsigned arena_ind, size_t dirty_max) {
	tsdn_t *tsdn = tsdn_fetch();
	base_t *base = base_new(tsdn, arena_ind,
	    &ehooks_default_extent_hooks, /* metadata_use_hooks */ true);
	assert_ptr_not_null(base, "Unexpected base_new failure");
	assert_false(hpa_central_init(central, base, &hpa_pool_test_hooks,
	        dirty_max, /* use_pool */ true),
	    "Unexpected hpa_central_init failure");
	hpa_test_shard_grow_mtx_init(grow_mtx);
	return base;
}

TEST_BEGIN(test_hpa_pool_mapping) {
	test_skip_if(!hpa_supported() || hpa_hugepage_size_exceeds_limit());
	hpa_pool_test_hooks_reset();

	uintptr_t aligned = 4 * (uintptr_t)HPA_CHUNK_SIZE;
	hpa_pool_test_map_result(0, aligned);
	hpa_central_t  central;
	malloc_mutex_t grow_mtx;
	base_t        *base = hpa_pool_test_central_init(&central, &grow_mtx,
	    HPA_TEST_ARENA_IND + 10, 0);

	bool      oom;
	hpdata_t *ps0 = hpa_central_extract_with_lock(
	    &central, &grow_mtx, 1000, /* hugify_eager */ false, &oom);
	hpdata_t *ps1 = hpa_central_extract_with_lock(
	    &central, &grow_mtx, 1001, /* hugify_eager */ false, &oom);
	expect_ptr_eq((void *)aligned, hpdata_addr_get(ps0),
	    "Aligned mapping should use slot zero");
	expect_ptr_eq((void *)(aligned + HUGEPAGE), hpdata_addr_get(ps1),
	    "Slots should ascend by one hugepage");
	expect_u_eq(1, hpa_pool_test_map_calls,
	    "Aligned mapping needs one map");
	expect_u_eq(0, hpa_pool_test_unmap_calls,
	    "Aligned mapping needs no trim");
	hpa_central_stats_t aligned_stats = hpa_pool_test_stats(&central);
	expect_u64_eq(0, aligned_stats.nchunk_align_misses,
	    "An aligned first mapping should not count a miss");
	base_delete(tsdn_fetch(), base);

	hpa_pool_test_hooks_reset();
	uintptr_t first = 8 * (uintptr_t)HPA_CHUNK_SIZE + HUGEPAGE;
	uintptr_t over = 12 * (uintptr_t)HPA_CHUNK_SIZE + 2 * HUGEPAGE;
	hpa_pool_test_map_result(0, first);
	hpa_pool_test_map_result(1, over);
	base = hpa_pool_test_central_init(&central, &grow_mtx,
	    HPA_TEST_ARENA_IND + 11, 0);
	ps0 = hpa_central_extract_with_lock(
	    &central, &grow_mtx, 1, /* hugify_eager */ false, &oom);
	uintptr_t trimmed = 13 * (uintptr_t)HPA_CHUNK_SIZE;
	expect_ptr_eq((void *)trimmed, hpdata_addr_get(ps0),
	    "Misaligned mapping should be trimmed to a chunk boundary");
	expect_u_eq(2, hpa_pool_test_map_calls,
	    "Misaligned mapping should retry");
	expect_u_eq(3, hpa_pool_test_unmap_calls,
	    "Misaligned mapping should discard and trim both sides");
	hpa_central_stats_t stats = hpa_pool_test_stats(&central);
	expect_u64_eq(1, stats.nchunk_maps, "One chunk should be mapped");
	expect_u64_eq(1, stats.nchunk_align_misses,
	    "The retry should count as an alignment miss");
	for (unsigned i = 0; i < hpa_pool_test_unmap_calls; i++) {
		expect_zu_gt(hpa_pool_test_unmap_sizes[i], 0,
		    "Zero-length trims must be skipped");
	}
	base_delete(tsdn_fetch(), base);
}
TEST_END

TEST_BEGIN(test_hpa_pool_hugify_and_growth) {
	test_skip_if(!hpa_supported() || hpa_hugepage_size_exceeds_limit());
	hpa_pool_test_hooks_reset();
	uintptr_t first = 16 * (uintptr_t)HPA_CHUNK_SIZE;
	uintptr_t second = first + HPA_CHUNK_SIZE;
	hpa_pool_test_map_result(0, first);
	hpa_pool_test_map_result(1, second);
	hpa_central_t  central;
	malloc_mutex_t grow_mtx;
	base_t        *base = hpa_pool_test_central_init(&central, &grow_mtx,
	    HPA_TEST_ARENA_IND + 12, 0);

	bool oom;
	for (size_t i = 0; i < HPA_CHUNK_NSLOTS; i++) {
		hpdata_t *ps = hpa_central_extract_with_lock(
		    &central, &grow_mtx, i, /* hugify_eager */ true, &oom);
		expect_ptr_eq((void *)(first + i * HUGEPAGE),
		    hpdata_addr_get(ps), "Unexpected slot address");
	}
	expect_u_eq(1, hpa_pool_test_hugify_calls,
	    "Eager mode should hugify once per chunk");
	expect_ptr_eq((void *)first, hpa_pool_test_last_hugify,
	    "Hugify should cover the first chunk");
	expect_zu_eq(HPA_CHUNK_SIZE, hpa_pool_test_last_hugify_size,
	    "Hugify should cover a whole chunk");

	hpdata_t *ps = hpa_central_extract_with_lock(&central, &grow_mtx,
	    HPA_CHUNK_NSLOTS, /* hugify_eager */ false, &oom);
	expect_ptr_eq((void *)second, hpdata_addr_get(ps),
	    "An exhausted chunk should cause another mapping");
	expect_u_eq(2, hpa_pool_test_map_calls, "Expected two chunk mappings");
	expect_u_eq(1, hpa_pool_test_hugify_calls,
	    "A lazy chunk should not be hugified");
	hpa_central_stats_t stats = hpa_pool_test_stats(&central);
	expect_zu_eq(2, stats.nchunks, "Two chunks should be mapped");
	expect_zu_eq(
	    HPA_CHUNK_NSLOTS + 1, stats.nactive, "All slots should be active");
	base_delete(tsdn_fetch(), base);
}
TEST_END

TEST_BEGIN(test_hpa_pool_reuse) {
	test_skip_if(!hpa_supported() || hpa_hugepage_size_exceeds_limit());
	hpa_pool_test_hooks_reset();
	/*
	 * Clean slots must start non-huge for the zero-purge check below;
	 * force the mode instead of skipping so the test stays
	 * deterministic on THP-always hosts too.
	 */
	system_thp_mode_t old_thp_mode = init_system_thp_mode;
	init_system_thp_mode = system_thp_mode_madvise;
	uintptr_t first = 20 * (uintptr_t)HPA_CHUNK_SIZE;
	uintptr_t second = first + HPA_CHUNK_SIZE;
	hpa_pool_test_map_result(0, first);
	hpa_pool_test_map_result(1, second);
	hpa_central_t  central;
	malloc_mutex_t grow_mtx;
	base_t        *base = hpa_pool_test_central_init(&central, &grow_mtx,
	    HPA_TEST_ARENA_IND + 13, 0);

	hpdata_t *slots[HPA_CHUNK_NSLOTS + 1];
	bool      oom;
	for (size_t i = 0; i < HPA_CHUNK_NSLOTS + 1; i++) {
		slots[i] = hpa_central_extract_with_lock(&central, &grow_mtx,
		    i, /* hugify_eager */ false, &oom);
	}
	hpdata_purged_when_empty_and_huge_set(slots[7], true);
	hpa_central_dalloc(tsdn_fetch(), &central, slots[7]);
	hpdata_t *reused = hpa_central_extract_with_lock(
	    &central, &grow_mtx, 999, /* hugify_eager */ false, &oom);
	expect_ptr_eq(slots[7], reused,
	    "First fit should reuse the returned slot");
	expect_true(hpdata_purged_when_empty_and_huge_get(reused),
	    "Reuse should preserve the purged-while-huge flag");
	expect_false(hpdata_purged_when_empty_and_huge_get(slots[8]),
	    "Fresh slots should not inherit the purged flag");
	unsigned maps_before = hpa_pool_test_map_calls;
	hpa_central_dalloc(tsdn_fetch(), &central, slots[HPA_CHUNK_NSLOTS]);
	expect_u_eq(0, hpa_pool_test_unmap_calls,
	    "The emptied high chunk should be retained as spare");
	hpa_central_stats_t stats = hpa_pool_test_stats(&central);
	expect_zu_eq(1, stats.nspare, "The high chunk should be spare");
	for (size_t i = 0; i < HPA_CHUNK_NSLOTS; i++) {
		hpa_central_dalloc(
		    tsdn_fetch(), &central, i == 7 ? reused : slots[i]);
	}
	expect_u_eq(1, hpa_pool_test_unmap_calls,
	    "Draining the second chunk should unmap exactly one chunk");
	expect_ptr_eq((void *)second, hpa_pool_test_unmap_addrs[0],
	    "The higher-addressed chunk should be unmapped");
	expect_zu_eq(HPA_CHUNK_SIZE, hpa_pool_test_unmap_sizes[0],
	    "Unmap should cover a whole chunk");
	stats = hpa_pool_test_stats(&central);
	expect_zu_eq(1, stats.nchunks, "Only the lower chunk should remain");
	expect_zu_eq(1, stats.nspare, "The lower chunk should be spare");
	expect_u64_eq(1, stats.nchunk_unmaps, "Exactly one chunk was unmapped");

	reused = hpa_central_extract_with_lock(&central, &grow_mtx, 1000,
	    /* hugify_eager */ false, &oom);
	expect_ptr_eq((void *)first, hpdata_addr_get(reused),
	    "The next extraction should reuse the lower spare");
	expect_u_eq(maps_before, hpa_pool_test_map_calls,
	    "Reusing the spare should not map another chunk");
	stats = hpa_pool_test_stats(&central);
	expect_u64_eq(2, stats.nreuses, "Both extractions should count");
	expect_u_eq(0, hpa_pool_test_purge_calls,
	    "Clean slots should not be purged");
	init_system_thp_mode = old_thp_mode;
	base_delete(tsdn_fetch(), base);
}
TEST_END

TEST_BEGIN(test_hpa_pool_extract_dirty_flag) {
	test_skip_if(!hpa_supported() || hpa_hugepage_size_exceeds_limit());
	/*
	 * The grow path recomputes purge eligibility only for true dirty-pool
	 * reuse; pin the flag that drives it.  Force the THP mode so fresh
	 * slots start clean and the clean case below stays deterministic on
	 * THP-always hosts too.
	 */
	system_thp_mode_t old_thp_mode = init_system_thp_mode;
	init_system_thp_mode = system_thp_mode_madvise;

	hpa_pool_test_hooks_reset();
	uintptr_t addr = 40 * (uintptr_t)HPA_CHUNK_SIZE;
	hpa_pool_test_map_result(0, addr);
	hpa_central_t  central;
	malloc_mutex_t grow_mtx;
	base_t        *base = hpa_pool_test_central_init(&central, &grow_mtx,
	    HPA_TEST_ARENA_IND + 21, 64 * HUGEPAGE);

	bool      oom;
	bool      dirty = true;
	hpdata_t *ps = hpa_central_extract_with_lock_dirty(&central,
	    &grow_mtx, 1, /* hugify_eager */ false, &oom, &dirty);
	assert_ptr_not_null(ps, "Unexpected extraction failure");
	expect_false(dirty, "Fresh slots should not report dirty");

	/* A clean return and re-extraction must still report clean. */
	hpa_central_dalloc(tsdn_fetch(), &central, ps);
	dirty = true;
	ps = hpa_central_extract_with_lock_dirty(&central, &grow_mtx, 2,
	    /* hugify_eager */ false, &oom, &dirty);
	assert_ptr_not_null(ps, "Unexpected extraction failure");
	expect_false(dirty, "Clean reused slots should not report dirty");

	/* A dirty return must report dirty on re-extraction. */
	hpa_pool_test_touch(ps, 1);
	hpa_central_dalloc(tsdn_fetch(), &central, ps);
	dirty = false;
	ps = hpa_central_extract_with_lock_dirty(&central, &grow_mtx, 3,
	    /* hugify_eager */ false, &oom, &dirty);
	assert_ptr_not_null(ps, "Unexpected extraction failure");
	expect_true(dirty, "Dirty reused slots should report dirty");
	base_delete(tsdn_fetch(), base);

	/* The legacy eden path never reports dirty. */
	hpa_test_hooks_reset();
	base = base_new(tsdn_fetch(), HPA_TEST_ARENA_IND + 22,
	    &ehooks_default_extent_hooks, /* metadata_use_hooks */ true);
	assert_ptr_not_null(base, "Unexpected base_new failure");
	assert_false(hpa_central_init(&central, base, &hpa_test_hooks,
	        /* dirty_max */ 0, /* use_pool */ false),
	    "Unexpected hpa_central_init failure");
	dirty = true;
	ps = hpa_central_extract_with_lock_dirty(&central, &grow_mtx, 4,
	    /* hugify_eager */ false, &oom, &dirty);
	expect_false(oom, "Unexpected HPA central OOM");
	expect_ptr_not_null(ps, "Unexpected HPA central extraction failure");
	expect_false(dirty, "Eden extraction should not report dirty");
	base_delete(tsdn_fetch(), base);

	init_system_thp_mode = old_thp_mode;
}
TEST_END

TEST_BEGIN(test_hpa_pool_failure_paths) {
	test_skip_if(!hpa_supported() || hpa_hugepage_size_exceeds_limit());
	hpa_pool_test_hooks_reset();

	hpa_central_t  central;
	malloc_mutex_t grow_mtx;
	base_t        *base = hpa_pool_test_central_init(&central, &grow_mtx,
	    HPA_TEST_ARENA_IND + 14, 0);
	hpa_pool_test_map_fail = true;
	bool oom = false;
	hpdata_t *ps = hpa_central_extract_with_lock(&central, &grow_mtx, 1,
	    /* hugify_eager */ false, &oom);
	expect_ptr_null(ps, "Map failure should not return hpdata");
	expect_true(oom, "Map failure should report OOM");
	expect_u_eq(1, hpa_pool_test_map_calls, "Expected one map attempt");

	hpa_pool_test_map_fail = false;
	hpa_pool_test_map_result(1, 28 * (uintptr_t)HPA_CHUNK_SIZE);
	ps = hpa_central_extract_with_lock(&central, &grow_mtx, 2,
	    /* hugify_eager */ false, &oom);
	expect_ptr_not_null(ps, "Retry should reuse the descriptor");
	expect_false(oom, "Successful retry should clear OOM");
	base_delete(tsdn_fetch(), base);

	hpa_base_hooks_reset();
	hpa_pool_test_hooks_reset();
	base = base_new(tsdn_fetch(), HPA_TEST_ARENA_IND + 15, &hpa_base_hooks,
	    /* metadata_use_hooks */ true);
	assert_ptr_not_null(base, "Unexpected base_new failure");
	hpa_base_fail_after_new = true;
	while (base_alloc(tsdn_fetch(), base, sizeof(hpdata_t), CACHELINE)
	    != NULL) {
	}

	assert_false(hpa_central_init(&central, base, &hpa_pool_test_hooks,
	        /* dirty_max */ 0, /* use_pool */ true),
	    "Unexpected hpa_central_init failure");
	hpa_test_shard_grow_mtx_init(&grow_mtx);
	oom = false;
	ps = hpa_central_extract_with_lock(&central, &grow_mtx, 3,
	    /* hugify_eager */ false, &oom);
	expect_ptr_null(ps, "Metadata OOM should not return hpdata");
	expect_true(oom, "Metadata allocation failure should report OOM");
	expect_u_eq(0, hpa_pool_test_map_calls,
	    "Metadata OOM should happen before any mapping");
	base_delete(tsdn_fetch(), base);
}
TEST_END

TEST_BEGIN(test_hpa_pool_fork) {
	test_skip_if(!hpa_supported() || hpa_hugepage_size_exceeds_limit());
	/*
	 * Prove the prefork/postfork handlers leave the central usable.  This
	 * deliberately does not fork(): prefork leaves both mutexes held, and
	 * forking while holding them would run the process-global atfork
	 * handlers (which acquire lower-rank locks) under witness.  The
	 * witness pre/postfork calls mirror jemalloc_fork.c: postfork_child
	 * reinitializes mutexes without popping the witness stack, so the
	 * witness reset must accompany it.  Real cross-fork behavior of the
	 * wiring is covered by fork smoke tests with the pool enabled.
	 */
	hpa_pool_test_hooks_reset();
	uintptr_t first = 32 * (uintptr_t)HPA_CHUNK_SIZE;
	hpa_pool_test_map_result(0, first);
	hpa_central_t  central;
	malloc_mutex_t grow_mtx;
	base_t        *base = hpa_pool_test_central_init(&central, &grow_mtx,
	    HPA_TEST_ARENA_IND + 16, 0);

	tsdn_t *tsdn = tsdn_fetch();
	tsd_t  *tsd = tsdn_tsd(tsdn);
	bool    oom = false;
	hpdata_t *ps0 = hpa_central_extract_with_lock(
	    &central, &grow_mtx, 1, /* hugify_eager */ false, &oom);
	expect_ptr_eq((void *)first, hpdata_addr_get(ps0),
	    "First extraction should take slot zero");

	witness_prefork(tsd_witness_tsdp_get(tsd));
	hpa_central_prefork(tsdn, &central);
	witness_postfork_parent(tsd_witness_tsdp_get(tsd));
	hpa_central_postfork_parent(tsdn, &central);
	hpdata_t *ps1 = hpa_central_extract_with_lock(
	    &central, &grow_mtx, 2, /* hugify_eager */ false, &oom);
	expect_false(oom, "Extraction after postfork_parent should succeed");
	expect_ptr_eq((void *)(first + HUGEPAGE), hpdata_addr_get(ps1),
	    "Extraction after postfork_parent should take slot one");

	witness_prefork(tsd_witness_tsdp_get(tsd));
	hpa_central_prefork(tsdn, &central);
	witness_postfork_child(tsd_witness_tsdp_get(tsd));
	hpa_central_postfork_child(tsdn, &central);
	bool      child_oom = false;
	hpdata_t *ps2 = hpa_central_extract_with_lock(
	    &central, &grow_mtx, 3, /* hugify_eager */ false, &child_oom);
	expect_false(child_oom,
	    "Extraction after postfork_child should succeed");
	expect_ptr_eq((void *)(first + 2 * HUGEPAGE), hpdata_addr_get(ps2),
	    "Extraction after postfork_child should take slot two");
	base_delete(tsdn_fetch(), base);
}
TEST_END

static void
hpa_pool_test_touch(hpdata_t *ps, size_t npages) {
	size_t                sz = npages * PAGE;
	hpdata_alloc_offset_t offset;
	assert_zu_eq(1, hpdata_find_alloc_offsets(ps, sz, &offset, 1),
	    "Expected one allocation offset");
	void *addr = hpdata_reserve_alloc_offset(ps, sz, &offset);
	hpdata_post_reserve_alloc_offsets(ps, sz, &offset, 1);
	hpdata_unreserve(ps, addr, sz);
}

TEST_BEGIN(test_hpa_pool_dirty_return) {
	test_skip_if(!hpa_supported() || hpa_hugepage_size_exceeds_limit());
	hpa_pool_test_hooks_reset();
	uintptr_t addr = 24 * (uintptr_t)HPA_CHUNK_SIZE;
	hpa_pool_test_map_result(0, addr);
	hpa_central_t  central;
	malloc_mutex_t grow_mtx;
	base_t        *base = hpa_pool_test_central_init(&central, &grow_mtx,
	    HPA_TEST_ARENA_IND + 17, 0);

	bool      oom;
	hpdata_t *ps = hpa_central_extract_with_lock(
	    &central, &grow_mtx, 0, /* hugify_eager */ false, &oom);
	hpdata_alloc_offset_t offset;
	expect_zu_eq(1, hpdata_find_alloc_offsets(ps, PAGE, &offset, 1),
	    "Expected one allocation offset");
	void *allocation = hpdata_reserve_alloc_offset(ps, PAGE, &offset);
	hpdata_post_reserve_alloc_offsets(ps, PAGE, &offset, 1);
	expect_ptr_eq((void *)addr, allocation,
	    "The first reservation should start at the pageslab address");
	hpdata_unreserve(ps, allocation, PAGE);
	hpa_central_dalloc(tsdn_fetch(), &central, ps);
	expect_u_eq(1, hpa_pool_test_purge_calls,
	    "Dirty return should purge exactly once");
	expect_ptr_eq((void *)addr, hpa_pool_test_last_purge,
	    "Dirty return should purge the pageslab address");
	expect_zu_eq(HUGEPAGE, hpa_pool_test_last_purge_size,
	    "Dirty return should purge one hugepage");
	expect_zu_eq(0, hpdata_ntouched_get(ps),
	    "Returned pageslab metadata should be clean");
	hpa_central_stats_t stats = hpa_pool_test_stats(&central);
	expect_u64_eq(
	    1, stats.ndalloc_purges, "Dirty-return purge should be counted");
	base_delete(tsdn_fetch(), base);
}
TEST_END

TEST_BEGIN(test_hpa_pool_dirty_keep_and_pick) {
	test_skip_if(!hpa_supported() || hpa_hugepage_size_exceeds_limit());
	hpa_pool_test_hooks_reset();
	uintptr_t addr = 32 * (uintptr_t)HPA_CHUNK_SIZE;
	hpa_pool_test_map_result(0, addr);
	/*
	 * Fresh pageslabs must start clean and non-huge for the touched-page
	 * counts below; force the mode instead of skipping so the test stays
	 * deterministic on THP-always hosts too.
	 */
	system_thp_mode_t old_thp_mode = init_system_thp_mode;
	init_system_thp_mode = system_thp_mode_madvise;
	hpa_central_t  central;
	malloc_mutex_t grow_mtx;
	base_t        *base = hpa_pool_test_central_init(&central, &grow_mtx,
	    HPA_TEST_ARENA_IND + 18, 64 * HUGEPAGE);

	bool      oom;
	hpdata_t *ps[4];
	for (size_t i = 0; i < 4; i++) {
		ps[i] = hpa_central_extract_with_lock(
		    &central, &grow_mtx, i, /* hugify_eager */ false, &oom);
	}
	hpa_pool_test_touch(ps[0], 1);
	hpdata_hugify(ps[1]);
	hpa_pool_test_touch(ps[2], 2);
	for (size_t i = 0; i < 4; i++) {
		hpa_central_dalloc(tsdn_fetch(), &central, ps[i]);
	}
	expect_u_eq(0, hpa_pool_test_purge_calls,
	    "Dirty returns under the cap should not purge");
	expect_true(hpdata_huge_get(ps[1]), "Pooled slot should stay huge");
	expect_false(hpdata_purge_allowed_get(ps[2]),
	    "Pooled slots should not carry purge eligibility");
	hpa_central_stats_t stats = hpa_pool_test_stats(&central);
	expect_zu_eq(0, stats.nactive, "All slots were returned");
	expect_zu_eq(HPA_CHUNK_NSLOTS, stats.nfree, "Pooled slots are free");
	expect_zu_eq(3, stats.ndirty, "Unexpected dirty slot count");
	expect_zu_eq(1, stats.ndirty_huge, "Unexpected dirty huge count");
	expect_zu_eq(1 + HUGEPAGE_PAGES + 2, stats.ndirty_pages,
	    "Unexpected dirty page count");
	expect_u64_eq(3, stats.ndalloc_dirty, "Unexpected kept-dirty count");
	expect_u64_eq(0, stats.ndalloc_purges, "Nothing should be purged");
	expect_zu_eq(0, stats.nspare, "Dirty slots should pin their chunk");

	hpdata_t *got = hpa_central_extract_with_lock(
	    &central, &grow_mtx, 100, /* hugify_eager */ false, &oom);
	expect_ptr_eq(ps[1], got, "Dirty huge slots should be picked first");
	expect_true(hpdata_huge_get(got), "Reuse should keep hugeness");
	expect_zu_eq(HUGEPAGE_PAGES, hpdata_ntouched_get(got),
	    "Reuse should keep touched pages");
	expect_u64_eq(100, hpdata_age_get(got), "Reuse should reset the age");
	got = hpa_central_extract_with_lock(
	    &central, &grow_mtx, 101, /* hugify_eager */ false, &oom);
	expect_ptr_eq(ps[2], got,
	    "The most recently returned dirty slot should be picked next");
	expect_zu_eq(
	    2, hpdata_ntouched_get(got), "Reuse should keep touched pages");
	got = hpa_central_extract_with_lock(
	    &central, &grow_mtx, 102, /* hugify_eager */ false, &oom);
	expect_ptr_eq(ps[0], got, "Older dirty slots should come next");
	got = hpa_central_extract_with_lock(
	    &central, &grow_mtx, 103, /* hugify_eager */ false, &oom);
	expect_ptr_eq(ps[3], got,
	    "Without dirty slots the lowest clean slot should be picked");

	stats = hpa_pool_test_stats(&central);
	expect_zu_eq(0, stats.ndirty, "No dirty slots should remain");
	expect_zu_eq(0, stats.ndirty_pages, "No dirty pages should remain");
	expect_u64_eq(4, stats.nreuses, "Unexpected reuse count");
	expect_u64_eq(3, stats.nreuses_dirty, "Unexpected dirty reuse count");
	expect_u64_eq(
	    1, stats.nreuses_dirty_huge, "Unexpected dirty huge reuse count");
	expect_zu_eq(4, stats.nactive, "Unexpected active slot count");
	expect_u_eq(1, hpa_pool_test_map_calls, "Reuse should not map");
	init_system_thp_mode = old_thp_mode;
	base_delete(tsdn_fetch(), base);
}
TEST_END

TEST_BEGIN(test_hpa_pool_dirty_trim) {
	test_skip_if(!hpa_supported() || hpa_hugepage_size_exceeds_limit());
	hpa_pool_test_hooks_reset();
	uintptr_t addr = 36 * (uintptr_t)HPA_CHUNK_SIZE;
	hpa_pool_test_map_result(0, addr);
	/*
	 * Fresh pageslabs must start clean and non-huge for the touched-page
	 * counts below; force the mode instead of skipping so the test stays
	 * deterministic on THP-always hosts too.
	 */
	system_thp_mode_t old_thp_mode = init_system_thp_mode;
	init_system_thp_mode = system_thp_mode_madvise;
	hpa_central_t  central;
	malloc_mutex_t grow_mtx;
	base_t        *base = hpa_pool_test_central_init(&central, &grow_mtx,
	    HPA_TEST_ARENA_IND + 19, HUGEPAGE + 2 * PAGE);

	bool      oom;
	hpdata_t *ps[5];
	for (size_t i = 0; i < 5; i++) {
		ps[i] = hpa_central_extract_with_lock(
		    &central, &grow_mtx, i, /* hugify_eager */ false, &oom);
	}
	hpa_pool_test_touch(ps[0], 1);
	hpdata_hugify(ps[1]);
	hpa_pool_test_touch(ps[2], 1);
	hpa_pool_test_touch(ps[3], 1);
	hpa_pool_test_touch(ps[4], 1);
	for (size_t i = 0; i < 3; i++) {
		hpa_central_dalloc(tsdn_fetch(), &central, ps[i]);
	}
	expect_u_eq(0, hpa_pool_test_purge_calls, "Cap reached, not exceeded");

	hpa_central_dalloc(tsdn_fetch(), &central, ps[3]);
	expect_u_eq(1, hpa_pool_test_purge_calls, "Exceeding the cap should purge");
	expect_ptr_eq(hpdata_addr_get(ps[0]), hpa_pool_test_last_purge,
	    "The oldest non-huge slot should be purged first");
	expect_zu_eq(HUGEPAGE, hpa_pool_test_last_purge_size,
	    "Eviction should purge the whole hugepage");
	expect_zu_eq(0, hpdata_ntouched_get(ps[0]), "Evicted slot is clean");

	hpa_central_dalloc(tsdn_fetch(), &central, ps[4]);
	expect_u_eq(2, hpa_pool_test_purge_calls, "Exceeding the cap should purge");
	expect_ptr_eq(hpdata_addr_get(ps[2]), hpa_pool_test_last_purge,
	    "Non-huge slots should be evicted before older huge ones");

	hpa_central_stats_t stats = hpa_pool_test_stats(&central);
	expect_zu_eq(3, stats.ndirty, "Unexpected dirty slot count");
	expect_zu_eq(HUGEPAGE_PAGES + 2, stats.ndirty_pages,
	    "Dirty pages should be back at the cap");
	expect_u64_eq(2, stats.ndirty_purges, "Unexpected eviction count");
	expect_u64_eq(5, stats.ndalloc_dirty, "Unexpected kept-dirty count");

	central.dirty_max = PAGE;
	hpdata_t *got = hpa_central_extract_with_lock(
	    &central, &grow_mtx, 10, /* hugify_eager */ false, &oom);
	expect_ptr_eq(ps[1], got, "Dirty huge slots should be picked first");
	hpa_central_dalloc(tsdn_fetch(), &central, got);
	expect_u_eq(5, hpa_pool_test_purge_calls,
	    "Lowering the cap should evict every dirty slot over it");
	expect_ptr_eq(hpdata_addr_get(ps[1]), hpa_pool_test_last_purge,
	    "Huge slots should be evicted after non-huge ones");
	expect_false(hpdata_huge_get(ps[1]), "Evicted slot is not huge");
	expect_true(hpdata_purged_when_empty_and_huge_get(ps[1]),
	    "Evicting a huge slot should record that it was huge");
	stats = hpa_pool_test_stats(&central);
	expect_zu_eq(0, stats.ndirty, "No dirty slots should remain");
	expect_zu_eq(0, stats.ndirty_pages, "No dirty pages should remain");
	expect_zu_eq(1, stats.nspare, "Clean chunk should become spare");
	init_system_thp_mode = old_thp_mode;
	base_delete(tsdn_fetch(), base);
}
TEST_END

TEST_BEGIN(test_hpa_pool_dirty_trim_unmaps) {
	test_skip_if(!hpa_supported() || hpa_hugepage_size_exceeds_limit());
	hpa_pool_test_hooks_reset();
	/* Forced madvise mode: see the dirty-pool tests above. */
	system_thp_mode_t old_thp_mode = init_system_thp_mode;
	init_system_thp_mode = system_thp_mode_madvise;
	uintptr_t first = 40 * (uintptr_t)HPA_CHUNK_SIZE;
	uintptr_t second = first + HPA_CHUNK_SIZE;
	hpa_pool_test_map_result(0, first);
	hpa_pool_test_map_result(1, second);
	hpa_central_t  central;
	malloc_mutex_t grow_mtx;
	base_t        *base = hpa_pool_test_central_init(&central, &grow_mtx,
	    HPA_TEST_ARENA_IND + 20, PAGE);

	hpdata_t *slots[HPA_CHUNK_NSLOTS + 1];
	bool      oom;
	for (size_t i = 0; i < HPA_CHUNK_NSLOTS + 1; i++) {
		slots[i] = hpa_central_extract_with_lock(&central, &grow_mtx, i,
		    /* hugify_eager */ false, &oom);
	}
	for (size_t i = 0; i < HPA_CHUNK_NSLOTS; i++) {
		hpa_central_dalloc(tsdn_fetch(), &central, slots[i]);
	}
	hpa_central_stats_t stats = hpa_pool_test_stats(&central);
	expect_zu_eq(1, stats.nspare, "The clean low chunk should be spare");

	hpa_pool_test_touch(slots[HPA_CHUNK_NSLOTS], 2);
	hpa_central_dalloc(tsdn_fetch(), &central, slots[HPA_CHUNK_NSLOTS]);
	expect_u_eq(1, hpa_pool_test_purge_calls,
	    "A return over the cap should be purged right away");
	expect_u_eq(1, hpa_pool_test_unmap_calls,
	    "Evicting the last slot of a chunk should unmap a spare");
	expect_ptr_eq((void *)second, hpa_pool_test_unmap_addrs[0],
	    "The higher-addressed chunk should be unmapped");
	stats = hpa_pool_test_stats(&central);
	expect_zu_eq(1, stats.nchunks, "One chunk should remain mapped");
	expect_zu_eq(1, stats.nspare, "The low chunk should stay spare");
	expect_zu_eq(0, stats.ndirty, "No dirty slots should remain");
	expect_u64_eq(1, stats.ndirty_purges, "Unexpected eviction count");
	init_system_thp_mode = old_thp_mode;
	base_delete(tsdn_fetch(), base);
}
TEST_END

int
main(void) {
	return test_no_reentrancy(test_hpa_central_extract_eden,
	    test_hpa_central_failure_paths, test_hpa_pool_mapping,
	    test_hpa_pool_hugify_and_growth, test_hpa_pool_reuse,
	    test_hpa_pool_extract_dirty_flag,
	    test_hpa_pool_failure_paths, test_hpa_pool_fork,
	    test_hpa_pool_dirty_return, test_hpa_pool_dirty_keep_and_pick,
	    test_hpa_pool_dirty_trim, test_hpa_pool_dirty_trim_unmaps);
}
