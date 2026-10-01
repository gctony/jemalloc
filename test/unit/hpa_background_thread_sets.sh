#!/bin/sh

# Pageslabs reused from the central dirty pool carry other arenas' dirty
# pages, which would throw off this test's per-arena dirty page counts.
export MALLOC_CONF="hpa_dirty_mult:0,hpa_min_purge_interval_ms:50,hpa_sec_nshards:0,experimental_hpa_start_huge_if_thp_always:false,experimental_hpa_central_dirty_max:0,hpa_shard_sets:true,hpa_shard_sets_nshards:2|0|3"
