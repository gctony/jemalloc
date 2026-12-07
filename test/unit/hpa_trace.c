#include "test/jemalloc_test.h"
#include "test/arena_util.h"

#include "jemalloc/internal/hpa_trace.h"

#define NALLOCS 16

TEST_BEGIN(test_hpa_trace_file) {
	test_skip_if(!opt_hpa || !hpa_trace_enabled);

	/*
	 * Large allocations go straight to the HPA: the .sh disables the SEC,
	 * and turns off cache_oblivious so that each pointer is its extent's
	 * address.
	 */
	unsigned ind = do_arena_create(-1, -1);
	int      flags = MALLOCX_ARENA(ind) | MALLOCX_TCACHE_NONE;
	void    *ptrs[NALLOCS];
	size_t   sizes[NALLOCS];
	for (unsigned i = 0; i < NALLOCS; i++) {
		sizes[i] = SC_LARGE_MINCLASS * (1 + i % 2);
		ptrs[i] = mallocx(sizes[i], flags);
		expect_ptr_not_null(ptrs[i], "Unexpected mallocx() failure");
	}
	for (unsigned i = 0; i < NALLOCS; i++) {
		dallocx(ptrs[i], flags);
	}
	hpa_trace_flush(tsd_tsdn(tsd_fetch()));

	char filename[PATH_MAX];
	malloc_snprintf(filename, sizeof(filename), "%s.%d.csv",
	    opt_experimental_hpa_trace_prefix, (int)getpid());
	FILE *f = fopen(filename, "r");
	assert_ptr_not_null(f, "Cannot open trace file %s", filename);
	char line[256];
	assert_ptr_not_null(fgets(line, sizeof(line), f), "Empty trace file");
	expect_str_eq(line, "shard_ind,addr,nsecs,probe,size\n",
	    "pa_data_preprocessor expects a header line");

	unsigned nallocs[NALLOCS] = {0};
	unsigned ndallocs[NALLOCS] = {0};
	uint64_t last_nsecs = 0;
	while (fgets(line, sizeof(line), f) != NULL) {
		unsigned           shard_ind;
		size_t             addr, size;
		unsigned long long nsecs;
		char               probe[16];
		expect_d_eq(sscanf(line, "%u,%zu,%llu,%15[^,],%zu", &shard_ind,
		                &addr, &nsecs, probe, &size),
		    5, "Malformed trace line: %s", line);
		expect_u64_ge(
		    (uint64_t)nsecs, last_nsecs, "Trace not in time order");
		last_nsecs = (uint64_t)nsecs;
		bool alloc = strcmp(probe, "hpa_alloc") == 0;
		expect_true(alloc || strcmp(probe, "hpa_dalloc") == 0,
		    "Unexpected probe %s", probe);
		for (unsigned i = 0; i < NALLOCS; i++) {
			if (addr != (size_t)(uintptr_t)ptrs[i]
			    || size != sizes[i]) {
				continue;
			}
			if (alloc) {
				nallocs[i]++;
			} else {
				ndallocs[i]++;
			}
			expect_u_le(ndallocs[i], nallocs[i],
			    "Range freed before it was allocated");
		}
	}
	fclose(f);
	unlink(filename);

	for (unsigned i = 0; i < NALLOCS; i++) {
		expect_u_gt(nallocs[i], 0, "Allocation %u not traced", i);
		expect_u_eq(
		    ndallocs[i], nallocs[i], "Deallocation %u not traced", i);
	}
}
TEST_END

int
main(void) {
	/* hpa:true in the .sh would abort init where the HPA is unsupported. */
	if (hpa_supported()) {
		opt_hpa = true;
	}
	return test_no_reentrancy(test_hpa_trace_file);
}
