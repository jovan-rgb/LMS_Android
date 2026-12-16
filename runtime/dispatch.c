/* Indirect call/jump dispatch, host<->guest call bridging, and traps. */
#include "rt.h"
#include "rt_table.h"
#include <stdatomic.h>
#include <string.h>
#include <time.h>

unsigned rt_module_count(unsigned m);

#define MAX_THUNKS 8192
static struct { ShimFn fn; const char *name; } g_thunks[MAX_THUNKS];
static _Atomic uint32_t g_nthunks;
static pthread_mutex_t g_thunk_lock = PTHREAD_MUTEX_INITIALIZER;

uint32_t rt_thunk(ShimFn fn, const char *name) {
    pthread_mutex_lock(&g_thunk_lock);
    uint32_t i = atomic_load_explicit(&g_nthunks, memory_order_relaxed);
    if (i >= MAX_THUNKS) rt_fatal("out of thunks");
    g_thunks[i].fn = fn;
    g_thunks[i].name = name;
    /* publish the slot only after its contents are written */
    atomic_store_explicit(&g_nthunks, i + 1, memory_order_release);
    pthread_mutex_unlock(&g_thunk_lock);
    return GUEST_THUNK_BASE + i * 4;
}

const char *rt_thunk_name(uint32_t a) {
    uint32_t n = atomic_load_explicit(&g_nthunks, memory_order_acquire);
    if (a >= GUEST_THUNK_BASE && (a - GUEST_THUNK_BASE) / 4 < n) return g_thunks[(a - GUEST_THUNK_BASE) / 4].name;
    return NULL;
}

/* Small direct-mapped cache in front of the sorted function table.
 * Guest threads on several cores resolve indirect calls at once, so each
 * entry carries a seqlock sequence number: odd while a fill is writing
 * addr/fn, even when stable. Readers stay lock-free; a torn read (one
 * function's address paired with another's code pointer, which used to
 * crash as "no recompiled code" or run the wrong function) is detected
 * by the sequence check and falls back to the table search. Fills are
 * serialised by g_cache_lock, which only the slow path ever takes. */
#define CACHE_BITS 14
typedef struct {
    _Atomic uint32_t seq;
    _Atomic uint32_t addr;
    _Atomic GuestFn fn;
} CacheEntry;
static CacheEntry g_cache[1 << CACHE_BITS];
static pthread_mutex_t g_cache_lock = PTHREAD_MUTEX_INITIALIZER;

static GuestFn cache_get(unsigned h, uint32_t a) {
    CacheEntry *e = &g_cache[h];
    uint32_t s1 = atomic_load_explicit(&e->seq, memory_order_acquire);
    if (s1 & 1) return NULL; /* a fill is in progress */
    uint32_t ea = atomic_load_explicit(&e->addr, memory_order_relaxed);
    GuestFn ef = atomic_load_explicit(&e->fn, memory_order_relaxed);
    uint32_t s2 = atomic_load_explicit(&e->seq, memory_order_acquire);
    if (s1 == s2 && ea == a) return ef; /* NULL (empty entry) also falls through */
    return NULL;
}

static void cache_put(unsigned h, uint32_t a, GuestFn fn) {
    CacheEntry *e = &g_cache[h];
    pthread_mutex_lock(&g_cache_lock);
    atomic_fetch_add_explicit(&e->seq, 1, memory_order_acq_rel); /* -> odd: writing */
    atomic_store_explicit(&e->addr, a, memory_order_relaxed);
    atomic_store_explicit(&e->fn, fn, memory_order_relaxed);
    atomic_fetch_add_explicit(&e->seq, 1, memory_order_release); /* -> even: stable */
    pthread_mutex_unlock(&g_cache_lock);
}

static GuestFn lookup(uint32_t a) {
    unsigned h = (a ^ (a >> 13)) & ((1 << CACHE_BITS) - 1);
    GuestFn hit = cache_get(h, a);
    if (hit) return hit;
    for (unsigned m = 0; m < g_nmodules; m++) {
        const FnEntry *t = g_modules[m].table;
        unsigned n = rt_module_count(m);
        if (!n || a < t[0].addr || a > t[n - 1].addr) continue;
        unsigned lo = 0, hi = n;
        while (lo < hi) {
            unsigned mid = (lo + hi) / 2;
            if (t[mid].addr < a) lo = mid + 1;
            else hi = mid;
        }
        if (lo < n && t[lo].addr == a) {
            cache_put(h, a, t[lo].fn);
            return t[lo].fn;
        }
    }
    return NULL;
}

void rt_call(CPU *c, uint32_t t) {
    if (t >= GUEST_THUNK_BASE) {
        uint32_t i = (t - GUEST_THUNK_BASE) / 4;
        if (i < atomic_load_explicit(&g_nthunks, memory_order_acquire)) {
            TRACE("-> %s", g_thunks[i].name);
            if (!g_thunks[i].fn)
                rt_fatal("unimplemented import %s (called from %08x)", g_thunks[i].name, M32(c->r[4]));
            g_thunks[i].fn(c);
            return;
        }
    }
    GuestFn fn = lookup(t);
    if (!fn) {
        uint32_t ret = M32(c->r[4]), esp = c->r[4];
        uint32_t a0 = M32(esp + 4);
        fprintf(stderr, "bad call: esp=%08x args %08x %08x %08x %08x\n", esp, a0, M32(esp + 8), M32(esp + 12), M32(esp + 16));
        if (a0 >= 0x10000) {
            uint32_t vt = M32(a0);
            fprintf(stderr, "  [arg0] = %08x %08x %08x %08x\n", vt, M32(a0 + 4), M32(a0 + 8), M32(a0 + 12));
            if (vt >= 0x10000) fprintf(stderr, "  vtbl: %08x %08x %08x ... [19]=%08x\n", M32(vt), M32(vt + 4), M32(vt + 8), M32(vt + 0x4c));
        }
        rt_fatal("no recompiled code at %08x (return address %08x)", t, ret);
    }
    fn(c);
}

uint32_t rt_invoke(CPU *c, uint32_t fn, int nargs, const uint32_t *args) {
    uint32_t saved_esp = c->r[4];
    for (int i = nargs - 1; i >= 0; i--) {
        c->r[4] -= 4;
        M32(c->r[4]) = args[i];
    }
    c->r[4] -= 4;
    M32(c->r[4]) = 0xFEEDF00Du; /* fake return address */
    rt_call(c, fn);
    /* works for both stdcall (callee popped) and cdecl (we restore) */
    c->r[4] = saved_esp;
    return c->r[0];
}

void rt_unimpl(CPU *c, uint32_t addr, const char *what) {
    rt_fatal("unimplemented instruction '%s' at %08x", what, addr);
}

void rt_int3(CPU *c, uint32_t addr) {
    rt_fatal("int3 at %08x", addr);
}

void rt_cpuid(CPU *c, uint32_t *eax, uint32_t *ebx, uint32_t *ecx, uint32_t *edx) {
    uint32_t leaf = *eax;
    if (leaf == 0) {
        *eax = 1;
        memcpy(ebx, "Genu", 4);
        memcpy(edx, "ineI", 4);
        memcpy(ecx, "ntel", 4);
    } else if (leaf == 1) {
        *eax = 0x00000F29; /* a Pentium 4 */
        *ebx = 0;
        *ecx = 0;
        *edx = (1u << 0) | (1u << 4) | (1u << 15) | (1u << 23) | (1u << 25) | (1u << 26); /* fpu tsc cmov mmx sse sse2 */
    } else {
        *eax = *ebx = *ecx = *edx = 0;
    }
}

uint64_t rt_rdtsc(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + ts.tv_nsec;
}
