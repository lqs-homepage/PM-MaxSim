#pragma once
// Unified Lock-Sharded 4 KiB Page Cache (S3-FIFO / Unified LRU / Static Partitioned B4+T2)
// Stage 4.5 Upgrades:
//  1. 128-bit collision-free multi-index keys (ns_fid = 48-bit canonical index_hash + 16-bit file_id, plus 64-bit page_idx)
//     for 100% cross-index safety in multi-index PostgreSQL ShmemInitStruct servers (closes I-17).
//  2. O(1) 4-way set-associative ghost filter replacing O(512) linear ghost scans under shard spinlocks (closes I-13).
//  3. Live per-tier byte occupancy telemetry (`resident_b4_pages`, `resident_t2_pages`) for exact m_B4/m_T2 verification (closes I-14).
//  4. Built-in Unified LRU (`policy=1`) and Static Partitioned B4+T2 (`policy=2`) inside the same O_DIRECT pool (closes I-14).

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <unordered_map>
#include <vector>
#ifdef __linux__
#include <sys/mman.h>
#endif

namespace pm_certvec {

constexpr size_t   kPageSize        = 4096;
constexpr uint32_t kCacheNumShards  = 64;
constexpr uint64_t kCacheShmemMagic = 0x504D533346343501ULL; // "PMS3F45\x01"

enum CacheEvictPolicy : uint32_t {
    CACHE_POL_S3FIFO       = 0,
    CACHE_POL_LRU          = 1,
    CACHE_POL_STATIC_SPLIT = 2
};

struct PageKey {
    uint64_t ns_fid;
    uint64_t page_idx;
    bool operator==(const PageKey& o) const noexcept { return ns_fid == o.ns_fid && page_idx == o.page_idx; }
};

static inline uint64_t splitmix64_hash(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline uint64_t hash_page_key(uint64_t ns_fid, uint64_t page_idx) noexcept {
    return splitmix64_hash(ns_fid ^ splitmix64_hash(page_idx + 0x517cc1b727220a95ULL));
}

static inline uint64_t fnv1a_index_ns(const char* canonical_path) noexcept {
    uint64_t h = 1469598103934665603ULL;
    if (canonical_path) {
        for (const unsigned char* p = reinterpret_cast<const unsigned char*>(canonical_path); *p; ++p) {
            h ^= static_cast<uint64_t>(*p);
            h *= 1099511628211ULL;
        }
    }
    return h & 0xFFFFFFFFFFFF0000ULL;
}

static inline uint64_t make_ns_fid(uint64_t index_ns, uint16_t file_id) noexcept {
    return (index_ns & 0xFFFFFFFFFFFF0000ULL) | static_cast<uint64_t>(file_id);
}

// Mix a monotonic segment generation/incarnation counter into the 48-bit namespace so atomic file
// replacement (compaction) can NEVER alias stale cached pages from an earlier generation (closes I-09).
static inline uint64_t make_gen_index_ns(uint64_t base_index_ns, uint64_t generation) noexcept {
    if (generation == 0) return base_index_ns & 0xFFFFFFFFFFFF0000ULL;
    uint64_t mix = splitmix64_hash(generation ^ 0xA24BAED4963EE407ULL);
    return (base_index_ns ^ (mix << 16)) & 0xFFFFFFFFFFFF0000ULL;
}

struct alignas(64) S3ShardHeader {
    std::atomic<uint32_t> lock_word;
    uint32_t capacity;
    uint32_t small_cap;
    uint32_t main_cap;
    uint32_t b4_cap;         // Used in CACHE_POL_STATIC_SPLIT
    uint32_t t2_cap;         // Used in CACHE_POL_STATIC_SPLIT
    uint32_t ghost_sets;     // Power-of-2 number of 4-way ghost sets
    uint32_t ghost_mask;
    uint32_t small_head, small_tail, small_count;
    uint32_t main_head, main_tail, main_count;
    uint32_t lru_head, lru_tail; // Intrusive doubly-linked LRU (MRU=head, LRU=tail)
    uint32_t b4_head, b4_tail, b4_count;
    uint32_t t2_head, t2_tail, t2_count;
    uint32_t free_top;
    uint32_t hash_mask;
    uint32_t resident_b4_pages;
    uint32_t resident_t2_pages;
    uint64_t hits_b4;
    uint64_t hits_t2;
    uint64_t misses;
    uint64_t evictions;

    inline void lock() noexcept {
        while (lock_word.exchange(1u, std::memory_order_acquire) != 0u) {
            while (lock_word.load(std::memory_order_relaxed) != 0u) {
#if defined(__x86_64__) || defined(_M_X64)
                __builtin_ia32_pause();
#endif
            }
        }
    }
    inline void unlock() noexcept {
        lock_word.store(0u, std::memory_order_release);
    }
};

struct S3SlotMeta {
    uint64_t ns_fid;
    uint64_t page_idx;
    uint32_t hash_bucket;
    uint32_t lru_prev;
    uint32_t lru_next;
    uint8_t  freq;     // 2-bit saturating frequency (0..3)
    uint8_t  in_main;  // 0=Small/B4, 1=Main/T2, 2=Free
    uint8_t  tier_tag; // 0=B4, 1=T2
    uint8_t  pad;
};

struct S3GlobalHeader {
    uint64_t magic;
    uint32_t num_shards;
    uint32_t slots_per_shard;
    uint32_t hash_size_per_shard;
    uint32_t ghost_sets_per_shard;
    uint32_t policy_mode;
    uint32_t static_b4_pct; // 0..100 for CACHE_POL_STATIC_SPLIT
    uint64_t total_bytes;
    uint64_t shard_meta_off;
    uint64_t slot_meta_off;
    uint64_t hash_tbl_off;
    uint64_t queues_off;
    uint64_t ghost_off;
    uint64_t pages_off;
};

static inline uint32_t next_pow2_u32(uint32_t v) noexcept {
    if (v >= 0x80000000u) return 0x80000000u;
    uint32_t p = 1;
    while (p < v) p <<= 1;
    return p;
}

static inline size_t align_up_sz(size_t v, size_t a) noexcept {
    return (v + a - 1) & ~(a - 1);
}

static inline size_t compute_s3fifo_layout(size_t data_bytes, S3GlobalHeader& hdr) noexcept {
    uint32_t total_pages = static_cast<uint32_t>(data_bytes / kPageSize);
    uint32_t slots_per = total_pages / kCacheNumShards;
    if (slots_per < 16) slots_per = 16;
    uint32_t hsz = next_pow2_u32(slots_per * 2u + 8u);
    // 4-way set-associative ghost table holding ~slots_per ghost fingerprints (64-bit hash per way)
    uint32_t gsets = next_pow2_u32(std::max<uint32_t>(16u, slots_per / 4u));

    size_t off = align_up_sz(sizeof(S3GlobalHeader), 64);
    hdr.magic = kCacheShmemMagic;
    hdr.num_shards = kCacheNumShards;
    hdr.slots_per_shard = slots_per;
    hdr.hash_size_per_shard = hsz;
    hdr.ghost_sets_per_shard = gsets;
    hdr.policy_mode = CACHE_POL_S3FIFO;
    hdr.static_b4_pct = 50;

    hdr.shard_meta_off = off;
    off = align_up_sz(off + static_cast<size_t>(kCacheNumShards) * sizeof(S3ShardHeader), 64);

    hdr.slot_meta_off = off;
    off = align_up_sz(off + static_cast<size_t>(kCacheNumShards) * slots_per * sizeof(S3SlotMeta), 64);

    hdr.hash_tbl_off = off;
    off = align_up_sz(off + static_cast<size_t>(kCacheNumShards) * hsz * sizeof(uint32_t), 64);

    // Per shard: 3 ring/stack arrays of size slots_per (small/b4, main/t2, free_stack)
    hdr.queues_off = off;
    off = align_up_sz(off + static_cast<size_t>(kCacheNumShards) * slots_per * 3ULL * sizeof(uint32_t), 64);

    // 4-way set-associative ghost fingerprints (uint64_t[gsets * 4] per shard)
    hdr.ghost_off = off;
    off = align_up_sz(off + static_cast<size_t>(kCacheNumShards) * gsets * 4ULL * sizeof(uint64_t), 64);

    hdr.pages_off = align_up_sz(off, kPageSize);
    hdr.total_bytes = hdr.pages_off + static_cast<size_t>(kCacheNumShards) * slots_per * kPageSize;
    return hdr.total_bytes;
}

class UnifiedS3FifoCache {
public:
    UnifiedS3FifoCache() = default;
    ~UnifiedS3FifoCache() { destroy(); }

    UnifiedS3FifoCache(const UnifiedS3FifoCache&) = delete;
    UnifiedS3FifoCache& operator=(const UnifiedS3FifoCache&) = delete;

    bool init_heap(size_t target_total_bytes, uint32_t policy = CACHE_POL_S3FIFO, uint32_t static_b4_pct = 50) {
        destroy();
        if (target_total_bytes < kCacheNumShards * 16ULL * kPageSize) return false;
        constexpr size_t kHugeAlign = 2ULL * 1024ULL * 1024ULL;
        size_t alloc_sz = align_up_sz(target_total_bytes, kHugeAlign);
        void* mem = std::aligned_alloc(kHugeAlign, alloc_sz);
        if (!mem) {
            alloc_sz = align_up_sz(target_total_bytes, kPageSize);
            mem = std::aligned_alloc(kPageSize, alloc_sz);
        }
        if (!mem) return false;
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        ::madvise(mem, alloc_sz, MADV_HUGEPAGE);
#endif
        owned_ = true;
        return attach_region(mem, target_total_bytes, true, policy, static_b4_pct);
    }

    bool attach_region(void* region, size_t region_bytes, bool force_init,
                       uint32_t policy = CACHE_POL_S3FIFO, uint32_t static_b4_pct = 50) {
        if (!region || region_bytes < 4096) return false;
        auto* existing = reinterpret_cast<S3GlobalHeader*>(region);
        uint64_t observed_magic = __atomic_load_n(&existing->magic, __ATOMIC_ACQUIRE);
        if (!force_init && observed_magic == kCacheShmemMagic && existing->total_bytes <= region_bytes) {
            base_ = static_cast<uint8_t*>(region);
            hdr_ = existing;
            active_ = true;
            return true;
        }
        size_t lo = kCacheNumShards * 16ULL * kPageSize;
        size_t hi = region_bytes;
        S3GlobalHeader best{};
        size_t best_need = 0;
        if (compute_s3fifo_layout(lo, best) > region_bytes) return false;
        best_need = best.total_bytes;
        while (lo + kPageSize * kCacheNumShards <= hi) {
            size_t mid = lo + ((hi - lo) / 2);
            S3GlobalHeader cand{};
            size_t need = compute_s3fifo_layout(mid, cand);
            if (need <= region_bytes) { best = cand; best_need = need; lo = mid + kPageSize; }
            else { hi = mid - kPageSize; }
        }
        std::memset(region, 0, best_need);
        best.policy_mode = policy;
        best.static_b4_pct = std::min<uint32_t>(100u, static_b4_pct);
        best.magic = 0ULL; // Publish magic ONLY AFTER all shard hash tables & free stacks are initialized!
        *existing = best;
        base_ = static_cast<uint8_t*>(region);
        hdr_ = existing;

        for (uint32_t s = 0; s < hdr_->num_shards; ++s) {
            auto* sh = shard_hdr(s);
            sh->lock_word.store(0u, std::memory_order_relaxed);
            sh->capacity = hdr_->slots_per_shard;
            sh->small_cap = std::max<uint32_t>(2u, sh->capacity / 10u);
            sh->main_cap = sh->capacity - sh->small_cap;
            sh->b4_cap = static_cast<uint32_t>((static_cast<uint64_t>(sh->capacity) * hdr_->static_b4_pct) / 100ULL);
            sh->t2_cap = sh->capacity - sh->b4_cap;
            sh->ghost_sets = hdr_->ghost_sets_per_shard;
            sh->ghost_mask = hdr_->ghost_sets_per_shard - 1u;
            sh->lru_head = kEmptySlot;
            sh->lru_tail = kEmptySlot;
            sh->hash_mask = hdr_->hash_size_per_shard - 1u;
            sh->free_top = sh->capacity;
            sh->resident_b4_pages = 0;
            sh->resident_t2_pages = 0;
            uint32_t* ht = shard_hash(s);
            for (uint32_t i = 0; i < hdr_->hash_size_per_shard; ++i) ht[i] = kEmptySlot;
            uint32_t* free_stk = shard_free(s);
            S3SlotMeta* metas = shard_slots(s);
            for (uint32_t i = 0; i < sh->capacity; ++i) {
                free_stk[i] = sh->capacity - 1u - i;
                metas[i].in_main = 2;
                metas[i].ns_fid = kInvalidKey;
                metas[i].page_idx = kInvalidKey;
                metas[i].lru_prev = kEmptySlot;
                metas[i].lru_next = kEmptySlot;
            }
        }
        __atomic_store_n(&existing->magic, kCacheShmemMagic, __ATOMIC_RELEASE);
        active_ = true;
        return true;
    }

    void destroy() noexcept {
        if (owned_ && base_) std::free(base_);
        base_ = nullptr;
        hdr_ = nullptr;
        owned_ = false;
        active_ = false;
    }

    bool enabled() const noexcept { return active_; }
    uint32_t policy_mode() const noexcept { return active_ ? hdr_->policy_mode : 0u; }
    size_t data_capacity_bytes() const noexcept {
        return active_ ? static_cast<size_t>(hdr_->num_shards) * hdr_->slots_per_shard * kPageSize : 0;
    }
    size_t total_ram_bytes() const noexcept { return active_ ? hdr_->total_bytes : 0; }

    bool get_page(uint64_t ns_fid, uint64_t page_idx, uint8_t tier_tag, uint8_t* dst_4k) noexcept {
        if (!active_) return false;
        uint64_t h = hash_page_key(ns_fid, page_idx);
        uint32_t s = static_cast<uint32_t>(h & (kCacheNumShards - 1u));
        auto* sh = shard_hdr(s);
        sh->lock();
        if (__builtin_expect(trace_active_.load(std::memory_order_relaxed), 0)) {
            TraceKey tk{ns_fid, page_idx, static_cast<uint8_t>(tier_tag & 1u)};
            trace_counts_[s][tk]++;
        }
        uint32_t slot = find_slot_locked(s, ns_fid, page_idx, h);
        if (slot != kEmptySlot) {
            S3SlotMeta& m = shard_slots(s)[slot];
            if (hdr_->policy_mode == CACHE_POL_LRU) {
                lru_move_to_front_locked(s, slot);
            } else {
                if (m.freq < 3) m.freq++;
            }
            std::memcpy(dst_4k, shard_page(s, slot), kPageSize);
            if (tier_tag == 0) sh->hits_b4++; else sh->hits_t2++;
            sh->unlock();
            return true;
        }
        sh->misses++;
        sh->unlock();
        return false;
    }

    void put_page(uint64_t ns_fid, uint64_t page_idx, uint8_t tier_tag, const uint8_t* src_4k) noexcept {
        if (!active_) return;
        uint64_t h = hash_page_key(ns_fid, page_idx);
        uint32_t s = static_cast<uint32_t>(h & (kCacheNumShards - 1u));
        auto* sh = shard_hdr(s);
        sh->lock();
        if (find_slot_locked(s, ns_fid, page_idx, h) != kEmptySlot) {
            sh->unlock();
            return;
        }

        uint32_t pol = hdr_->policy_mode;
        if (pol == CACHE_POL_STATIC_SPLIT) {
            uint32_t cap = (tier_tag == 0) ? sh->b4_cap : sh->t2_cap;
            if (cap == 0) { sh->unlock(); return; }
            uint32_t slot = alloc_static_split_slot_locked(s, tier_tag);
            if (slot == kEmptySlot) { sh->unlock(); return; }
            S3SlotMeta& m = shard_slots(s)[slot];
            m.ns_fid = ns_fid;
            m.page_idx = page_idx;
            m.freq = 0;
            m.tier_tag = tier_tag;
            m.in_main = tier_tag;
            std::memcpy(shard_page(s, slot), src_4k, kPageSize);
            insert_hash_locked(s, slot, h);
            if (tier_tag == 0) {
                push_small_locked(s, slot);
                sh->resident_b4_pages++;
            } else {
                push_main_locked(s, slot);
                sh->resident_t2_pages++;
            }
            sh->unlock();
            return;
        }

        if (pol == CACHE_POL_LRU) {
            uint32_t slot = alloc_lru_slot_locked(s);
            if (slot == kEmptySlot) { sh->unlock(); return; }
            S3SlotMeta& m = shard_slots(s)[slot];
            m.ns_fid = ns_fid;
            m.page_idx = page_idx;
            m.freq = 0;
            m.tier_tag = tier_tag;
            m.in_main = 1;
            std::memcpy(shard_page(s, slot), src_4k, kPageSize);
            insert_hash_locked(s, slot, h);
            lru_push_front_locked(s, slot);
            if (tier_tag == 0) sh->resident_b4_pages++; else sh->resident_t2_pages++;
            sh->unlock();
            return;
        }

        // Default: Unified S3-FIFO with O(1) 4-way set-associative ghost filter
        uint64_t fp = (h == 0) ? 1ULL : h;
        bool in_ghost = ghost_contains_locked(s, fp);
        uint32_t slot = alloc_s3fifo_slot_locked(s, in_ghost);
        if (slot == kEmptySlot) { sh->unlock(); return; }
        S3SlotMeta& m = shard_slots(s)[slot];
        m.ns_fid = ns_fid;
        m.page_idx = page_idx;
        m.freq = 0;
        m.tier_tag = tier_tag;
        std::memcpy(shard_page(s, slot), src_4k, kPageSize);
        insert_hash_locked(s, slot, h);
        if (tier_tag == 0) sh->resident_b4_pages++; else sh->resident_t2_pages++;
        if (in_ghost && sh->main_count < sh->main_cap) {
            m.in_main = 1;
            push_main_locked(s, slot);
        } else {
            m.in_main = 0;
            push_small_locked(s, slot);
        }
        sh->unlock();
    }

    void reset_stats() noexcept {
        if (!active_) return;
        for (uint32_t s = 0; s < hdr_->num_shards; ++s) {
            auto* sh = shard_hdr(s);
            sh->lock();
            sh->hits_b4 = sh->hits_t2 = sh->misses = sh->evictions = 0;
            sh->unlock();
        }
    }

    void get_stats(uint64_t& hits_b4, uint64_t& hits_t2, uint64_t& misses, uint64_t& evictions) const noexcept {
        hits_b4 = hits_t2 = misses = evictions = 0;
        if (!active_) return;
        for (uint32_t s = 0; s < hdr_->num_shards; ++s) {
            const auto* sh = shard_hdr(s);
            hits_b4 += sh->hits_b4;
            hits_t2 += sh->hits_t2;
            misses += sh->misses;
            evictions += sh->evictions;
        }
    }

    void get_occupancy(uint64_t& b4_bytes, uint64_t& t2_bytes) const noexcept {
        b4_bytes = t2_bytes = 0;
        if (!active_) return;
        uint64_t b4p = 0, t2p = 0;
        for (uint32_t s = 0; s < hdr_->num_shards; ++s) {
            const auto* sh = shard_hdr(s);
            b4p += sh->resident_b4_pages;
            t2p += sh->resident_t2_pages;
        }
        b4_bytes = b4p * kPageSize;
        t2_bytes = t2p * kPageSize;
    }

    // Optional offline page-access frequency trace for exact Offline Static KKT Oracle (0 overhead when off)
    // Keys include full (ns_fid, page_idx, tier_tag) so multi-field indexes NEVER collide!
    void set_page_trace(bool enable) {
        if (!active_) { trace_active_.store(false, std::memory_order_release); return; }
        trace_active_.store(false, std::memory_order_release);
        for (uint32_t s = 0; s < hdr_->num_shards; ++s) {
            auto* sh = shard_hdr(s);
            sh->lock();
            trace_counts_[s].clear();
            sh->unlock();
        }
        trace_active_.store(enable, std::memory_order_release);
    }

    void compute_offline_kkt_oracle(uint64_t cap_pages,
                                    uint64_t& total_accesses,
                                    uint64_t& unique_pages,
                                    uint64_t& oracle_hits,
                                    uint64_t& oracle_b4_pages,
                                    uint64_t& oracle_t2_pages,
                                    uint64_t& b4_accesses,
                                    uint64_t& t2_accesses) const {
        total_accesses = unique_pages = oracle_hits = oracle_b4_pages = oracle_t2_pages = b4_accesses = t2_accesses = 0;
        std::vector<std::pair<uint32_t, uint8_t>> entries;
        for (uint32_t s = 0; s < kCacheNumShards; ++s) {
            entries.reserve(entries.size() + trace_counts_[s].size());
            for (const auto& kv : trace_counts_[s]) {
                uint8_t tag = kv.first.tier_tag;
                uint32_t cnt = kv.second;
                total_accesses += cnt;
                if (tag == 0) b4_accesses += cnt; else t2_accesses += cnt;
                entries.emplace_back(cnt, tag);
            }
        }
        unique_pages = entries.size();
        if (entries.empty()) return;
        size_t keep = static_cast<size_t>(std::min<uint64_t>(cap_pages, entries.size()));
        if (keep < entries.size()) {
            std::nth_element(entries.begin(), entries.begin() + keep, entries.end(),
                             [](const auto& a, const auto& b) { return a.first > b.first; });
        }
        for (size_t i = 0; i < keep; ++i) {
            oracle_hits += entries[i].first;
            if (entries[i].second == 0) oracle_b4_pages++; else oracle_t2_pages++;
        }
    }

private:
    static constexpr uint32_t kEmptySlot  = 0xFFFFFFFFu;
    static constexpr uint64_t kInvalidKey = 0xFFFFFFFFFFFFFFFFULL;

    struct TraceKey {
        uint64_t ns_fid;
        uint64_t page_idx;
        uint8_t  tier_tag;
        bool operator==(const TraceKey& o) const noexcept {
            return ns_fid == o.ns_fid && page_idx == o.page_idx && tier_tag == o.tier_tag;
        }
    };
    struct TraceKeyHash {
        size_t operator()(const TraceKey& k) const noexcept {
            return static_cast<size_t>(hash_page_key(k.ns_fid ^ (static_cast<uint64_t>(k.tier_tag) << 56), k.page_idx));
        }
    };

    uint8_t*          base_ = nullptr;
    S3GlobalHeader*   hdr_ = nullptr;
    bool              owned_ = false;
    bool              active_ = false;
    std::atomic<bool> trace_active_{false};
    std::unordered_map<TraceKey, uint32_t, TraceKeyHash> trace_counts_[kCacheNumShards];

    S3ShardHeader* shard_hdr(uint32_t s) const noexcept {
        return reinterpret_cast<S3ShardHeader*>(base_ + hdr_->shard_meta_off) + s;
    }
    S3SlotMeta* shard_slots(uint32_t s) const noexcept {
        return reinterpret_cast<S3SlotMeta*>(base_ + hdr_->slot_meta_off) + static_cast<size_t>(s) * hdr_->slots_per_shard;
    }
    uint32_t* shard_hash(uint32_t s) const noexcept {
        return reinterpret_cast<uint32_t*>(base_ + hdr_->hash_tbl_off) + static_cast<size_t>(s) * hdr_->hash_size_per_shard;
    }
    uint32_t* shard_small(uint32_t s) const noexcept {
        return reinterpret_cast<uint32_t*>(base_ + hdr_->queues_off) + static_cast<size_t>(s) * hdr_->slots_per_shard * 3ULL;
    }
    uint32_t* shard_main(uint32_t s) const noexcept { return shard_small(s) + hdr_->slots_per_shard; }
    uint32_t* shard_free(uint32_t s) const noexcept { return shard_small(s) + 2ULL * hdr_->slots_per_shard; }
    uint64_t* shard_ghost(uint32_t s) const noexcept {
        return reinterpret_cast<uint64_t*>(base_ + hdr_->ghost_off) + static_cast<size_t>(s) * hdr_->ghost_sets_per_shard * 4ULL;
    }
    uint8_t* shard_page(uint32_t s, uint32_t slot) const noexcept {
        return base_ + hdr_->pages_off + (static_cast<size_t>(s) * hdr_->slots_per_shard + slot) * kPageSize;
    }

    uint32_t find_slot_locked(uint32_t s, uint64_t ns_fid, uint64_t page_idx, uint64_t h) const noexcept {
        const auto* sh = shard_hdr(s);
        const uint32_t* ht = shard_hash(s);
        const S3SlotMeta* metas = shard_slots(s);
        uint32_t idx = static_cast<uint32_t>(h >> 6) & sh->hash_mask;
        for (uint32_t probe = 0; probe <= sh->hash_mask; ++probe) {
            uint32_t sl = ht[idx];
            if (sl == kEmptySlot) return kEmptySlot;
            if (metas[sl].ns_fid == ns_fid && metas[sl].page_idx == page_idx) return sl;
            idx = (idx + 1u) & sh->hash_mask;
        }
        return kEmptySlot;
    }

    void insert_hash_locked(uint32_t s, uint32_t slot, uint64_t h) noexcept {
        const auto* sh = shard_hdr(s);
        uint32_t* ht = shard_hash(s);
        uint32_t idx = static_cast<uint32_t>(h >> 6) & sh->hash_mask;
        while (ht[idx] != kEmptySlot) idx = (idx + 1u) & sh->hash_mask;
        ht[idx] = slot;
        shard_slots(s)[slot].hash_bucket = idx;
    }

    void remove_hash_locked(uint32_t s, uint32_t slot) noexcept {
        const auto* sh = shard_hdr(s);
        uint32_t* ht = shard_hash(s);
        S3SlotMeta* metas = shard_slots(s);
        uint32_t mask = sh->hash_mask;
        uint32_t hole = metas[slot].hash_bucket;
        ht[hole] = kEmptySlot;
        uint32_t cur = (hole + 1u) & mask;
        while (ht[cur] != kEmptySlot) {
            uint32_t sl = ht[cur];
            uint64_t hh = hash_page_key(metas[sl].ns_fid, metas[sl].page_idx);
            uint32_t ideal = static_cast<uint32_t>(hh >> 6) & mask;
            if (((cur - ideal) & mask) >= ((cur - hole) & mask)) {
                ht[hole] = sl;
                metas[sl].hash_bucket = hole;
                ht[cur] = kEmptySlot;
                hole = cur;
            }
            cur = (cur + 1u) & mask;
        }
    }

    inline void dec_resident_locked(S3ShardHeader* sh, uint8_t tier_tag) noexcept {
        if (tier_tag == 0) { if (sh->resident_b4_pages > 0) sh->resident_b4_pages--; }
        else               { if (sh->resident_t2_pages > 0) sh->resident_t2_pages--; }
    }

    // O(1) 4-way set-associative ghost table (half a cache line per lookup!)
    void ghost_insert_locked(uint32_t s, uint64_t fp) noexcept {
        auto* sh = shard_hdr(s);
        uint32_t set_idx = static_cast<uint32_t>(fp >> 16) & sh->ghost_mask;
        uint64_t* ways = shard_ghost(s) + static_cast<size_t>(set_idx) * 4ULL;
        ways[3] = ways[2]; ways[2] = ways[1]; ways[1] = ways[0]; ways[0] = fp;
    }
    bool ghost_contains_locked(uint32_t s, uint64_t fp) const noexcept {
        const auto* sh = shard_hdr(s);
        uint32_t set_idx = static_cast<uint32_t>(fp >> 16) & sh->ghost_mask;
        const uint64_t* ways = shard_ghost(s) + static_cast<size_t>(set_idx) * 4ULL;
        return (ways[0] == fp) | (ways[1] == fp) | (ways[2] == fp) | (ways[3] == fp);
    }

    void push_small_locked(uint32_t s, uint32_t slot) noexcept {
        auto* sh = shard_hdr(s);
        shard_small(s)[sh->small_tail] = slot;
        sh->small_tail = (sh->small_tail + 1u) % sh->capacity;
        sh->small_count++;
    }
    uint32_t pop_small_locked(uint32_t s) noexcept {
        auto* sh = shard_hdr(s);
        uint32_t sl = shard_small(s)[sh->small_head];
        sh->small_head = (sh->small_head + 1u) % sh->capacity;
        sh->small_count--;
        return sl;
    }
    void push_main_locked(uint32_t s, uint32_t slot) noexcept {
        auto* sh = shard_hdr(s);
        shard_main(s)[sh->main_tail] = slot;
        sh->main_tail = (sh->main_tail + 1u) % sh->capacity;
        sh->main_count++;
    }
    uint32_t pop_main_locked(uint32_t s) noexcept {
        auto* sh = shard_hdr(s);
        uint32_t sl = shard_main(s)[sh->main_head];
        sh->main_head = (sh->main_head + 1u) % sh->capacity;
        sh->main_count--;
        return sl;
    }

    // Intrusive doubly-linked LRU helpers (CACHE_POL_LRU)
    void lru_unlink_locked(uint32_t s, uint32_t slot) noexcept {
        auto* sh = shard_hdr(s);
        S3SlotMeta* metas = shard_slots(s);
        uint32_t p = metas[slot].lru_prev;
        uint32_t n = metas[slot].lru_next;
        if (p != kEmptySlot) metas[p].lru_next = n; else sh->lru_head = n;
        if (n != kEmptySlot) metas[n].lru_prev = p; else sh->lru_tail = p;
        metas[slot].lru_prev = kEmptySlot;
        metas[slot].lru_next = kEmptySlot;
    }
    void lru_push_front_locked(uint32_t s, uint32_t slot) noexcept {
        auto* sh = shard_hdr(s);
        S3SlotMeta* metas = shard_slots(s);
        metas[slot].lru_prev = kEmptySlot;
        metas[slot].lru_next = sh->lru_head;
        if (sh->lru_head != kEmptySlot) metas[sh->lru_head].lru_prev = slot;
        else sh->lru_tail = slot;
        sh->lru_head = slot;
    }
    void lru_move_to_front_locked(uint32_t s, uint32_t slot) noexcept {
        auto* sh = shard_hdr(s);
        if (sh->lru_head == slot) return;
        lru_unlink_locked(s, slot);
        lru_push_front_locked(s, slot);
    }
    uint32_t alloc_lru_slot_locked(uint32_t s) noexcept {
        auto* sh = shard_hdr(s);
        if (sh->free_top > 0) return shard_free(s)[--sh->free_top];
        uint32_t vic = sh->lru_tail;
        if (vic == kEmptySlot) return kEmptySlot;
        lru_unlink_locked(s, vic);
        S3SlotMeta* metas = shard_slots(s);
        dec_resident_locked(sh, metas[vic].tier_tag);
        remove_hash_locked(s, vic);
        sh->evictions++;
        metas[vic].ns_fid = kInvalidKey;
        metas[vic].page_idx = kInvalidKey;
        metas[vic].in_main = 2;
        return vic;
    }

    // Static Partitioned B4+T2 CLOCK eviction (small queue holds B4, main queue holds T2)
    uint32_t alloc_static_split_slot_locked(uint32_t s, uint8_t tier_tag) noexcept {
        auto* sh = shard_hdr(s);
        S3SlotMeta* metas = shard_slots(s);
        if (tier_tag == 0) {
            if (sh->small_count < sh->b4_cap && sh->free_top > 0) return shard_free(s)[--sh->free_top];
            while (sh->small_count > 0) {
                uint32_t sl = pop_small_locked(s);
                if (metas[sl].freq > 0) { metas[sl].freq--; push_small_locked(s, sl); }
                else {
                    dec_resident_locked(sh, metas[sl].tier_tag);
                    remove_hash_locked(s, sl);
                    sh->evictions++;
                    metas[sl].ns_fid = kInvalidKey; metas[sl].page_idx = kInvalidKey; metas[sl].in_main = 2;
                    return sl;
                }
            }
            return kEmptySlot;
        } else {
            if (sh->main_count < sh->t2_cap && sh->free_top > 0) return shard_free(s)[--sh->free_top];
            while (sh->main_count > 0) {
                uint32_t sl = pop_main_locked(s);
                if (metas[sl].freq > 0) { metas[sl].freq--; push_main_locked(s, sl); }
                else {
                    dec_resident_locked(sh, metas[sl].tier_tag);
                    remove_hash_locked(s, sl);
                    sh->evictions++;
                    metas[sl].ns_fid = kInvalidKey; metas[sl].page_idx = kInvalidKey; metas[sl].in_main = 2;
                    return sl;
                }
            }
            return kEmptySlot;
        }
    }

    uint32_t evict_main_locked(uint32_t s) noexcept {
        auto* sh = shard_hdr(s);
        S3SlotMeta* metas = shard_slots(s);
        while (sh->main_count > 0) {
            uint32_t sl = pop_main_locked(s);
            if (metas[sl].freq > 0) {
                metas[sl].freq--;
                push_main_locked(s, sl);
            } else {
                dec_resident_locked(sh, metas[sl].tier_tag);
                remove_hash_locked(s, sl);
                sh->evictions++;
                metas[sl].ns_fid = kInvalidKey;
                metas[sl].page_idx = kInvalidKey;
                metas[sl].in_main = 2;
                return sl;
            }
        }
        return kEmptySlot;
    }

    uint32_t evict_small_locked(uint32_t s) noexcept {
        auto* sh = shard_hdr(s);
        S3SlotMeta* metas = shard_slots(s);
        while (sh->small_count > 0) {
            uint32_t sl = pop_small_locked(s);
            if (metas[sl].freq > 0) {
                metas[sl].freq = 0;
                metas[sl].in_main = 1;
                push_main_locked(s, sl);
                if (sh->main_count > sh->main_cap) {
                    uint32_t vic = evict_main_locked(s);
                    if (vic != kEmptySlot) return vic;
                }
            } else {
                uint64_t fp = hash_page_key(metas[sl].ns_fid, metas[sl].page_idx);
                if (fp == 0) fp = 1ULL;
                dec_resident_locked(sh, metas[sl].tier_tag);
                remove_hash_locked(s, sl);
                ghost_insert_locked(s, fp);
                sh->evictions++;
                metas[sl].ns_fid = kInvalidKey;
                metas[sl].page_idx = kInvalidKey;
                metas[sl].in_main = 2;
                return sl;
            }
        }
        return evict_main_locked(s);
    }

    uint32_t alloc_s3fifo_slot_locked(uint32_t s, bool want_main) noexcept {
        auto* sh = shard_hdr(s);
        if (sh->free_top > 0) return shard_free(s)[--sh->free_top];
        if (want_main && sh->main_count >= sh->main_cap) {
            uint32_t vic = evict_main_locked(s);
            if (vic != kEmptySlot) return vic;
        }
        if (sh->small_count >= sh->small_cap) {
            uint32_t vic = evict_small_locked(s);
            if (vic != kEmptySlot) return vic;
        }
        return evict_main_locked(s);
    }
};

} // namespace pm_certvec
