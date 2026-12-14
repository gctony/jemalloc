#include "jemalloc/internal/jemalloc_preamble.h"

#include "jemalloc/internal/hpa.h"
#include "jemalloc/internal/hpa_central.h"
#include "jemalloc/internal/witness.h"

typedef union hpa_chunk_slot_u hpa_chunk_slot_t;
union hpa_chunk_slot_u {
	hpdata_t      hpdata;
	unsigned char padding[CACHELINE_CEILING(sizeof(hpdata_t))];
};

struct hpa_chunk_s {
	/* Keep slots first so that a pageslab and its index identify the chunk. */
	hpa_chunk_slot_t slots[HPA_CHUNK_NSLOTS];
	void            *addr;
	/* Set for slots on loan, dirty in the pool, or being purged by it. */
	fb_group_t allocated[FB_NGROUPS(HPA_CHUNK_NSLOTS)];
	size_t     nallocated;
	size_t     hw;
	ql_elm(hpa_chunk_t) link;
	ql_elm(hpa_chunk_t) free_link;
};

static hpa_chunk_t *
hpa_central_desc_pop(hpa_central_t *central) {
	hpa_chunk_t *chunk = ql_first(&central->free_descs);
	if (chunk != NULL) {
		ql_remove(&central->free_descs, chunk, free_link);
	}
	return chunk;
}

static void
hpa_central_desc_push(hpa_central_t *central, hpa_chunk_t *chunk) {
	ql_elm_new(chunk, free_link);
	ql_head_insert(&central->free_descs, chunk, free_link);
}

static void
hpa_central_chunk_insert(hpa_central_t *central, hpa_chunk_t *chunk) {
	ql_elm_new(chunk, link);
	hpa_chunk_t *iter;
	ql_foreach (iter, &central->chunks, link) {
		if ((uintptr_t)chunk->addr < (uintptr_t)iter->addr) {
			ql_before_insert(&central->chunks, iter, chunk, link);
			return;
		}
	}
	ql_tail_insert(&central->chunks, chunk, link);
}

static void *
hpa_central_map(hpa_central_t *central, bool *r_misaligned) {
	*r_misaligned = false;
	void *addr = central->hooks.map(HPA_CHUNK_SIZE);
	if (addr == NULL) {
		return NULL;
	}
	assert(HUGEPAGE_ADDR2BASE(addr) == addr);
	if (ALIGNMENT_ADDR2BASE(addr, HPA_CHUNK_SIZE) == addr) {
		return addr;
	}

	*r_misaligned = true;
	central->hooks.unmap(addr, HPA_CHUNK_SIZE);

	const size_t alloc_size = 2 * HPA_CHUNK_SIZE - HUGEPAGE;
	void        *alloc = central->hooks.map(alloc_size);
	if (alloc == NULL) {
		return NULL;
	}
	assert(HUGEPAGE_ADDR2BASE(alloc) == alloc);

	addr = (void *)ALIGNMENT_CEILING((uintptr_t)alloc, HPA_CHUNK_SIZE);
	size_t lead = (uintptr_t)addr - (uintptr_t)alloc;
	size_t trail = alloc_size - lead - HPA_CHUNK_SIZE;
	if (lead != 0) {
		central->hooks.unmap(alloc, lead);
	}
	if (trail != 0) {
		central->hooks.unmap(
		    (void *)((byte_t *)addr + HPA_CHUNK_SIZE), trail);
	}
	return addr;
}

#define HPA_EDEN_SIZE (128 * HUGEPAGE)

bool
hpa_central_init(hpa_central_t *central, base_t *base, const hpa_hooks_t *hooks,
    size_t dirty_max, bool use_pool) {
	/* malloc_conf processing should have filtered out these cases. */
	assert(hpa_supported());
	central->use_pool = use_pool;
	bool err;
	err = malloc_mutex_init(&central->grow_mtx, "hpa_central_grow",
	    WITNESS_RANK_HPA_CENTRAL_GROW, malloc_mutex_rank_exclusive);
	if (err) {
		return true;
	}
	if (malloc_mutex_init(&central->mtx, "hpa_central",
	        WITNESS_RANK_HPA_CENTRAL, malloc_mutex_rank_exclusive)) {
		return true;
	}

	ql_new(&central->chunks);
	central->spare = NULL;
	ql_new(&central->free_descs);
	hpdata_empty_list_init(&central->dirty_huge);
	hpdata_empty_list_init(&central->dirty_nonhuge);
	central->dirty_max = dirty_max;
	memset(&central->stats, 0, sizeof(central->stats));
	central->base = base;
	central->eden = NULL;
	central->eden_len = 0;
	atomic_store_zu(&central->age_counter, 0, ATOMIC_RELAXED);
	central->hooks = *hooks;
	return false;
}

static hpdata_t *
hpa_central_take_slot_locked(
    hpa_central_t *central, hpa_chunk_t *chunk, size_t ind, bool *fresh) {
	assert(ind < HPA_CHUNK_NSLOTS);
	assert(ind <= chunk->hw);
	assert(!fb_get(chunk->allocated, HPA_CHUNK_NSLOTS, ind));
	*fresh = ind == chunk->hw;
	if (*fresh) {
		chunk->hw++;
	}
	fb_set(chunk->allocated, HPA_CHUNK_NSLOTS, ind);
	chunk->nallocated++;
	if (central->spare == chunk) {
		central->spare = NULL;
		central->stats.nspare = 0;
	}
	central->stats.nactive++;
	central->stats.nfree--;
	central->stats.nextracts++;
	if (!*fresh) {
		central->stats.nreuses++;
	}
	return &chunk->slots[ind].hpdata;
}

static hpdata_t *
hpa_central_extract_clean_locked(
    hpa_central_t *central, bool *fresh, hpa_chunk_t **r_chunk) {
	hpa_chunk_t *chunk;
	ql_foreach (chunk, &central->chunks, link) {
		if (chunk->nallocated == HPA_CHUNK_NSLOTS) {
			continue;
		}
		size_t ind = fb_ffu(chunk->allocated, HPA_CHUNK_NSLOTS, 0);
		*r_chunk = chunk;
		return hpa_central_take_slot_locked(central, chunk, ind, fresh);
	}
	return NULL;
}

static hpdata_empty_list_t *
hpa_central_dirty_list(hpa_central_t *central, const hpdata_t *ps) {
	return hpdata_huge_get(ps) ? &central->dirty_huge
	                           : &central->dirty_nonhuge;
}

static void
hpa_central_dirty_stats_add(hpa_central_t *central, const hpdata_t *ps) {
	central->stats.ndirty++;
	central->stats.ndirty_huge += hpdata_huge_get(ps) ? 1 : 0;
	central->stats.ndirty_pages += hpdata_ntouched_get(ps);
}

static void
hpa_central_dirty_stats_sub(hpa_central_t *central, const hpdata_t *ps) {
	assert(central->stats.ndirty > 0);
	assert(central->stats.ndirty_pages >= hpdata_ntouched_get(ps));
	central->stats.ndirty--;
	central->stats.ndirty_huge -= hpdata_huge_get(ps) ? 1 : 0;
	central->stats.ndirty_pages -= hpdata_ntouched_get(ps);
}

static hpdata_t *
hpa_central_extract_dirty_locked(hpa_central_t *central) {
	hpdata_empty_list_t *list = &central->dirty_huge;
	hpdata_t            *ps = hpdata_empty_list_first(list);
	if (ps == NULL) {
		list = &central->dirty_nonhuge;
		ps = hpdata_empty_list_first(list);
		if (ps == NULL) {
			return NULL;
		}
	}
	hpdata_empty_list_remove(list, ps);
	hpa_central_dirty_stats_sub(central, ps);
	central->stats.nactive++;
	central->stats.nfree--;
	central->stats.nextracts++;
	central->stats.nreuses++;
	central->stats.nreuses_dirty++;
	if (hpdata_huge_get(ps)) {
		central->stats.nreuses_dirty_huge++;
	}
	return ps;
}

/*
 * Dirty huge slots first, then dirty non-huge ones (most recently returned
 * first in both), then the lowest-addressed clean slot.
 */
static hpdata_t *
hpa_central_extract_locked(
    hpa_central_t *central, bool *dirty, bool *fresh, hpa_chunk_t **r_chunk) {
	hpdata_t *ps = hpa_central_extract_dirty_locked(central);
	*dirty = ps != NULL;
	if (ps != NULL) {
		*fresh = false;
		*r_chunk = NULL;
		return ps;
	}
	return hpa_central_extract_clean_locked(central, fresh, r_chunk);
}

static void
hpa_central_slot_init(
    hpdata_t *ps, void *addr, uint64_t age, bool start_as_huge, bool fresh) {
	bool purged_when_empty_and_huge = false;
	if (!fresh) {
		assert(hpdata_empty(ps));
		assert(hpdata_ntouched_get(ps) == 0);
		assert(!hpdata_in_psset_get(ps));
		purged_when_empty_and_huge =
		    hpdata_purged_when_empty_and_huge_get(ps);
	}
	hpdata_init(ps, addr, age, start_as_huge);
	if (!fresh) {
		hpdata_purged_when_empty_and_huge_set(
		    ps, purged_when_empty_and_huge);
	}
}

static void
hpa_central_slot_prepare(hpdata_t *ps, hpa_chunk_t *chunk, uint64_t age,
    bool hugify_eager, bool dirty, bool fresh) {
	if (dirty) {
		/* Keep the touched pages and hugeness for the next owner. */
		assert(hpdata_empty(ps));
		assert(!hpdata_in_psset_get(ps));
		hpdata_age_set(ps, age);
		hpdata_assert_consistent(ps);
		return;
	}
	bool start_as_huge = hugify_eager
	    || (init_system_thp_mode == system_thp_mode_always
	        && opt_experimental_hpa_start_huge_if_thp_always);
	size_t ind = ((byte_t *)ps - (byte_t *)chunk->slots)
	    / sizeof(hpa_chunk_slot_t);
	void *addr = (void *)((byte_t *)chunk->addr + ind * HUGEPAGE);
	hpa_central_slot_init(ps, addr, age, start_as_huge, fresh);
}

static hpdata_t *
hpa_alloc_ps(tsdn_t *tsdn, hpa_central_t *central) {
	return (hpdata_t *)base_alloc(
	    tsdn, central->base, sizeof(hpdata_t), CACHELINE);
}

/* Non-pooled path: carve hugepages out of eden with no cross-shard reuse. */
static hpdata_t *
hpa_central_extract_eden(tsdn_t *tsdn, hpa_central_t *central, size_t size,
    uint64_t age, bool hugify_eager, bool *oom) {
	/* Don't yet support big allocations; these should get filtered out. */
	assert(size <= HUGEPAGE);
	malloc_mutex_lock(tsdn, &central->grow_mtx);
	*oom = false;

	hpdata_t *ps = NULL;
	bool      start_as_huge = hugify_eager
	    || (init_system_thp_mode == system_thp_mode_always
	        && opt_experimental_hpa_start_huge_if_thp_always);

	/* Is eden a perfect fit? */
	if (central->eden != NULL && central->eden_len == HUGEPAGE) {
		ps = hpa_alloc_ps(tsdn, central);
		if (ps == NULL) {
			*oom = true;
			malloc_mutex_unlock(tsdn, &central->grow_mtx);
			return NULL;
		}
		hpdata_init(ps, central->eden, age, start_as_huge);
		central->eden = NULL;
		central->eden_len = 0;
		malloc_mutex_unlock(tsdn, &central->grow_mtx);
		return ps;
	}

	/*
	 * We're about to try to allocate from eden by splitting.  If eden is
	 * NULL, we have to allocate it too.  Otherwise, we just have to
	 * allocate an edata_t for the new psset.
	 */
	if (central->eden == NULL) {
		/* Allocate address space, bailing if we fail. */
		void *new_eden = central->hooks.map(HPA_EDEN_SIZE);
		if (new_eden == NULL) {
			*oom = true;
			malloc_mutex_unlock(tsdn, &central->grow_mtx);
			return NULL;
		}
		if (hugify_eager) {
			central->hooks.hugify(
			    new_eden, HPA_EDEN_SIZE, /* sync */ false);
		}
		ps = hpa_alloc_ps(tsdn, central);
		if (ps == NULL) {
			central->hooks.unmap(new_eden, HPA_EDEN_SIZE);
			*oom = true;
			malloc_mutex_unlock(tsdn, &central->grow_mtx);
			return NULL;
		}
		central->eden = new_eden;
		central->eden_len = HPA_EDEN_SIZE;
	} else {
		/* Eden is already nonempty; only need an edata for ps. */
		ps = hpa_alloc_ps(tsdn, central);
		if (ps == NULL) {
			*oom = true;
			malloc_mutex_unlock(tsdn, &central->grow_mtx);
			return NULL;
		}
	}
	assert(ps != NULL);
	assert(central->eden != NULL);
	assert(central->eden_len > HUGEPAGE);
	assert(central->eden_len % HUGEPAGE == 0);
	assert(HUGEPAGE_ADDR2BASE(central->eden) == central->eden);

	hpdata_init(ps, central->eden, age, start_as_huge);

	char *eden_char = (char *)central->eden;
	eden_char += HUGEPAGE;
	central->eden = (void *)eden_char;
	central->eden_len -= HUGEPAGE;

	malloc_mutex_unlock(tsdn, &central->grow_mtx);

	return ps;
}

hpdata_t *
hpa_central_extract(tsdn_t *tsdn, hpa_central_t *central, size_t size,
    uint64_t age, bool hugify_eager, bool *oom, bool *r_dirty) {
	/* Don't yet support big allocations; these should get filtered out. */
	assert(size <= HUGEPAGE);
	/* The local shard must have serialized attempts to grow. */
	witness_assert_positive_depth_to_rank(
	    tsdn_witness_tsdp_get(tsdn), WITNESS_RANK_HPA_SHARD_GROW);
	/* Every path below either returns NULL or overrides this. */
	*r_dirty = false;
	if (!central->use_pool) {
		return hpa_central_extract_eden(
		    tsdn, central, size, age, hugify_eager, oom);
	}
	*oom = false;

	bool         dirty = false;
	bool         fresh;
	hpa_chunk_t *chunk;
	malloc_mutex_lock(tsdn, &central->mtx);
	hpdata_t *ps = hpa_central_extract_locked(
	    central, &dirty, &fresh, &chunk);
	malloc_mutex_unlock(tsdn, &central->mtx);
	if (ps != NULL) {
		*r_dirty = dirty;
		hpa_central_slot_prepare(
		    ps, chunk, age, hugify_eager, dirty, fresh);
		return ps;
	}

	malloc_mutex_lock(tsdn, &central->grow_mtx);
	malloc_mutex_lock(tsdn, &central->mtx);
	ps = hpa_central_extract_locked(central, &dirty, &fresh, &chunk);
	if (ps != NULL) {
		malloc_mutex_unlock(tsdn, &central->mtx);
		malloc_mutex_unlock(tsdn, &central->grow_mtx);
		*r_dirty = dirty;
		hpa_central_slot_prepare(
		    ps, chunk, age, hugify_eager, dirty, fresh);
		return ps;
	}
	assert(central->spare == NULL);
	chunk = hpa_central_desc_pop(central);
	malloc_mutex_unlock(tsdn, &central->mtx);

	if (chunk == NULL) {
		chunk = (hpa_chunk_t *)base_alloc(
		    tsdn, central->base, sizeof(hpa_chunk_t), CACHELINE);
		if (chunk == NULL) {
			*oom = true;
			malloc_mutex_unlock(tsdn, &central->grow_mtx);
			return NULL;
		}
	}

	bool  misaligned;
	void *addr = hpa_central_map(central, &misaligned);
	if (addr == NULL) {
		malloc_mutex_lock(tsdn, &central->mtx);
		hpa_central_desc_push(central, chunk);
		malloc_mutex_unlock(tsdn, &central->mtx);
		*oom = true;
		malloc_mutex_unlock(tsdn, &central->grow_mtx);
		return NULL;
	}
	if (hugify_eager) {
		/* Hugification style is global, so this is needed once per chunk. */
		central->hooks.hugify(addr, HPA_CHUNK_SIZE, /* sync */ false);
	}

	chunk->addr = addr;
	fb_init(chunk->allocated, HPA_CHUNK_NSLOTS);
	chunk->nallocated = 0;
	chunk->hw = 0;
	malloc_mutex_lock(tsdn, &central->mtx);
	hpa_central_chunk_insert(central, chunk);
	central->stats.nchunks++;
	central->stats.nchunk_maps++;
	if (misaligned) {
		central->stats.nchunk_align_misses++;
	}
	central->stats.nfree += HPA_CHUNK_NSLOTS;
	/*
	 * Take the new chunk's first slot directly: slots returned while the
	 * mutex was dropped would otherwise be picked ahead of it, leaving the
	 * new chunk mapped but unused.
	 */
	ps = hpa_central_take_slot_locked(central, chunk, 0, &fresh);
	assert(fresh);
	malloc_mutex_unlock(tsdn, &central->mtx);
	malloc_mutex_unlock(tsdn, &central->grow_mtx);

	hpa_central_slot_prepare(ps, chunk, age, hugify_eager,
	    /* dirty */ false, fresh);
	return ps;
}

static hpa_chunk_t *
hpa_central_chunk_of(hpdata_t *ps, size_t *r_ind) {
	void  *addr = hpdata_addr_get(ps);
	void  *chunk_addr = ALIGNMENT_ADDR2BASE(addr, HPA_CHUNK_SIZE);
	size_t ind = ((uintptr_t)addr - (uintptr_t)chunk_addr) >> LG_HUGEPAGE;
	assert(ind < HPA_CHUNK_NSLOTS);
	hpa_chunk_t *chunk = (hpa_chunk_t *)((byte_t *)ps
	    - ind * sizeof(hpa_chunk_slot_t));
	assert(chunk->addr == chunk_addr);
	assert(&chunk->slots[ind].hpdata == ps);
	*r_ind = ind;
	return chunk;
}

/* Purges the whole hugepage, not just the pages we know were touched. */
static void
hpa_central_slot_purge(hpa_central_t *central, hpdata_t *ps) {
	hpdata_purged_when_empty_and_huge_set(ps, hpdata_huge_get(ps));
	central->hooks.purge(hpdata_addr_get(ps), HUGEPAGE);
	hpdata_alloc_allowed_set(ps, false);
	hpdata_purge_state_t purge_state;
	size_t               nranges;
	hpdata_purge_begin(ps, &purge_state, &nranges);
	void  *purge_addr;
	size_t purge_size;
	while (hpdata_purge_next(ps, &purge_state, &purge_addr, &purge_size)) {
	}
	if (hpdata_huge_get(ps)) {
		hpdata_dehugify(ps);
	}
	hpdata_purge_end(ps, &purge_state);
	hpdata_alloc_allowed_set(ps, true);
}

/*
 * Makes a pooled slot clean and free.  Returns the address of a chunk the
 * caller must unmap after dropping the mutex, or NULL.
 */
static void *
hpa_central_slot_free_locked(
    hpa_central_t *central, hpa_chunk_t *chunk, size_t ind) {
	assert(fb_get(chunk->allocated, HPA_CHUNK_NSLOTS, ind));
	fb_unset(chunk->allocated, HPA_CHUNK_NSLOTS, ind);
	assert(chunk->nallocated > 0);
	chunk->nallocated--;
	if (chunk->nallocated != 0) {
		return NULL;
	}
	assert(fb_empty(chunk->allocated, HPA_CHUNK_NSLOTS));
	if (central->spare == NULL) {
		central->spare = chunk;
		central->stats.nspare = 1;
		return NULL;
	}
	hpa_chunk_t *victim;
	if ((uintptr_t)central->spare->addr < (uintptr_t)chunk->addr) {
		victim = chunk;
	} else {
		victim = central->spare;
		central->spare = chunk;
	}
	void *victim_addr = victim->addr;
	ql_remove(&central->chunks, victim, link);
	hpa_central_desc_push(central, victim);
	central->stats.nchunks--;
	central->stats.nfree -= HPA_CHUNK_NSLOTS;
	central->stats.nchunk_unmaps++;
	return victim_addr;
}

/*
 * Purges the oldest dirty slots, non-huge first, until under dirty_max.
 * There is deliberately no bound on how many victims one return can purge
 * synchronously; bounding foreground trim (and trimming in the background)
 * is a graduation item, not needed for the experimental opt-in.
 */
static void
hpa_central_dirty_trim_locked(tsdn_t *tsdn, hpa_central_t *central) {
	malloc_mutex_assert_owner(tsdn, &central->mtx);
	while (central->stats.ndirty_pages > (central->dirty_max >> LG_PAGE)) {
		hpdata_empty_list_t *list = &central->dirty_nonhuge;
		if (hpdata_empty_list_empty(list)) {
			list = &central->dirty_huge;
		}
		hpdata_t *victim = hpdata_empty_list_last(list);
		assert(victim != NULL);
		hpdata_empty_list_remove(list, victim);
		hpa_central_dirty_stats_sub(central, victim);
		malloc_mutex_unlock(tsdn, &central->mtx);

		hpa_central_slot_purge(central, victim);
		size_t       ind;
		hpa_chunk_t *chunk = hpa_central_chunk_of(victim, &ind);

		malloc_mutex_lock(tsdn, &central->mtx);
		central->stats.ndirty_purges++;
		void *unmap_addr = hpa_central_slot_free_locked(
		    central, chunk, ind);
		if (unmap_addr != NULL) {
			malloc_mutex_unlock(tsdn, &central->mtx);
			central->hooks.unmap(unmap_addr, HPA_CHUNK_SIZE);
			malloc_mutex_lock(tsdn, &central->mtx);
		}
	}
}

void
hpa_central_dalloc(tsdn_t *tsdn, hpa_central_t *central, hpdata_t *ps) {
	witness_assert_depth_to_rank(
	    tsdn_witness_tsdp_get(tsdn), WITNESS_RANK_HPA_SHARD, 0);
	assert(hpdata_empty(ps));
	assert(!hpdata_in_psset_get(ps));
	assert(!hpdata_changing_state_get(ps));
	if (!central->use_pool) {
		central->hooks.unmap(hpdata_addr_get(ps), HUGEPAGE);
		return;
	}
	/* Pooled pageslabs belong to no shard, even if they stay dirty. */
	hpdata_shard_clear(ps);

	bool dirty = hpdata_ntouched_get(ps) > 0;
	if (dirty && central->dirty_max > 0) {
		/* Leave policy state to the next owner's shard. */
		assert(hpdata_alloc_allowed_get(ps));
		hpdata_purge_allowed_set(ps, false);
		hpdata_disallow_hugify(ps);

		malloc_mutex_lock(tsdn, &central->mtx);
		hpdata_empty_list_prepend(
		    hpa_central_dirty_list(central, ps), ps);
		hpa_central_dirty_stats_add(central, ps);
		central->stats.nactive--;
		central->stats.nfree++;
		central->stats.ndallocs++;
		central->stats.ndalloc_dirty++;
		hpa_central_dirty_trim_locked(tsdn, central);
		malloc_mutex_unlock(tsdn, &central->mtx);
		return;
	}

	if (dirty) {
		hpa_central_slot_purge(central, ps);
	}
	size_t       ind;
	hpa_chunk_t *chunk = hpa_central_chunk_of(ps, &ind);
	malloc_mutex_lock(tsdn, &central->mtx);
	central->stats.nactive--;
	central->stats.nfree++;
	central->stats.ndallocs++;
	if (dirty) {
		central->stats.ndalloc_purges++;
	}
	void *victim_addr = hpa_central_slot_free_locked(central, chunk, ind);
	malloc_mutex_unlock(tsdn, &central->mtx);

	if (victim_addr != NULL) {
		central->hooks.unmap(victim_addr, HPA_CHUNK_SIZE);
	}
}

void
hpa_central_stats_read(
    tsdn_t *tsdn, hpa_central_t *central, hpa_central_stats_t *stats) {
	malloc_mutex_lock(tsdn, &central->mtx);
	*stats = central->stats;
	malloc_mutex_unlock(tsdn, &central->mtx);
}

/*
 * A fork landing mid-operation (a shard return or a trim in flight) can
 * strand slots in the child: still bitmap-allocated but on no list, pinning
 * virtual memory without corrupting anything.  The child cannot find them
 * and fork cannot wait for them, so this keeps the same trade-off as the
 * baseline fork handling; only the locks are reset here.
 */
void
hpa_central_prefork(tsdn_t *tsdn, hpa_central_t *central) {
	malloc_mutex_prefork(tsdn, &central->grow_mtx);
	malloc_mutex_prefork(tsdn, &central->mtx);
}

void
hpa_central_postfork_parent(tsdn_t *tsdn, hpa_central_t *central) {
	malloc_mutex_postfork_parent(tsdn, &central->mtx);
	malloc_mutex_postfork_parent(tsdn, &central->grow_mtx);
}

void
hpa_central_postfork_child(tsdn_t *tsdn, hpa_central_t *central) {
	malloc_mutex_postfork_child(tsdn, &central->mtx);
	malloc_mutex_postfork_child(tsdn, &central->grow_mtx);
}
