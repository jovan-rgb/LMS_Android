/* Host-side regression test for the indirect-call cache (runtime/dispatch.c)
 * and the guest heap/VA allocator (runtime/heap.c). No game files needed:
 * a fake module table is registered, then many threads resolve indirect
 * calls concurrently while cache entries churn. A torn cache read (one
 * function's address paired with another's code pointer) runs the wrong
 * function here, which the per-call identity check catches.
 *
 * Build & run (see .github/workflows/ci.yml):
 *   clang -I runtime -DGAME_MARVEL tests/dispatch_cache_test.c \
 *       runtime/dispatch.c runtime/heap.c -pthread -o dispatch_cache_test
 *   ./dispatch_cache_test
 */
#define _GNU_SOURCE
#include "rt.h"
#include "rt_table.h"
#include <pthread.h>
#include <stdarg.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

/* Symbols normally provided by runtime/main.c and runtime/modules.c. */
uint8_t *MEM;
int g_log_level = 0;
char g_game_dir[1024] = ".";
char g_save_dir[1024] = ".";

void rt_fatal(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
    abort();
}

#define NFNS 16
static __thread int t_expect = -1;
static __thread int t_errors;

#define DEFN(n) \
    static void fn_##n(CPU *c) { \
        c->r[0] = 1000 + (n); \
        if (t_expect != (n)) t_errors++; \
    }
DEFN(0) DEFN(1) DEFN(2) DEFN(3) DEFN(4) DEFN(5) DEFN(6) DEFN(7)
DEFN(8) DEFN(9) DEFN(10) DEFN(11) DEFN(12) DEFN(13) DEFN(14) DEFN(15)
#undef DEFN

static GuestFn const k_fns[NFNS] = {
    fn_0, fn_1, fn_2, fn_3, fn_4, fn_5, fn_6, fn_7,
    fn_8, fn_9, fn_10, fn_11, fn_12, fn_13, fn_14, fn_15,
};

#define NENT 20000
static FnEntry g_test_table[NENT];
static uint32_t ent_addr(int i) { return 0x400000u + (uint32_t)i * 16u; }

const FnModule g_modules[] = {{"test", g_test_table, NENT}};
const unsigned g_nmodules = 1;
unsigned rt_module_count(unsigned m) { (void)m; return NENT; }

static void *worker(void *arg) {
    uint32_t seed = (uint32_t)(uintptr_t)arg * 2654435761u + 1;
    CPU *c = calloc(1, sizeof(CPU));
    for (int iter = 0; iter < 300000; iter++) {
        seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
        int idx = (int)(seed % NENT);
        int want = idx % NFNS;
        t_expect = want;
        rt_call(c, ent_addr(idx));
        if ((int)c->r[0] != 1000 + want) t_errors++;
        t_expect = -1;
    }
    free(c);
    return (void *)(intptr_t)t_errors;
}

static int failures;

#define CHECK(cond, ...) do { \
    if (!(cond)) { fprintf(stderr, "FAIL: "); fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); failures++; } \
} while (0)

int main(void) {
    MEM = mmap(NULL, 1ull << 32, PROT_READ | PROT_WRITE,
               MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (MEM == MAP_FAILED) { perror("mmap guest memory"); return 1; }

    for (int i = 0; i < NENT; i++) {
        g_test_table[i].addr = ent_addr(i);
        g_test_table[i].fn = k_fns[i % NFNS];
    }

    /* concurrent indirect-call resolution through the seqlock cache */
    enum { NTHREADS = 8 };
    pthread_t th[NTHREADS];
    for (intptr_t i = 0; i < NTHREADS; i++)
        if (pthread_create(&th[i], NULL, worker, (void *)(i + 1)))
            { fprintf(stderr, "FAIL: cannot create worker thread\n"); return 1; }
    int total = 0;
    for (int i = 0; i < NTHREADS; i++) {
        void *rc;
        pthread_join(th[i], &rc);
        total += (int)(uintptr_t)rc;
    }
    CHECK(total == 0, "dispatch cache: %d wrong-function dispatches under concurrency", total);

    /* heap: alloc/write/free/coalesce/realloc keeps contents intact */
    uint32_t a = gmalloc(1000), b = gmalloc(2000), d = gmalloc(3000);
    CHECK(a && b && d, "gmalloc returned NULL");
    memset(MEM + a, 0xA1, 1000);
    memset(MEM + b, 0xB2, 2000);
    memset(MEM + d, 0xC3, 3000);
    gfree(b);
    uint32_t e = gmalloc(1500);
    CHECK(e == b, "gmalloc did not reuse the freed block (%08x != %08x)", e, b);
    memset(MEM + e, 0xE4, 1500);
    uint32_t d2 = grealloc(d, 6000);
    CHECK(d2 != 0, "grealloc failed");
    if (d2) {
        int ok = 1;
        for (int i = 0; i < 3000; i++) if (MEM[d2 + i] != 0xC3) ok = 0;
        CHECK(ok, "grealloc lost the old contents");
    }
    CHECK(MEM[a] == 0xA1 && MEM[e] == 0xE4, "heap neighbours corrupted");
    gfree(a); gfree(d2); gfree(e);

    /* VirtualAlloc: a requested free address is honoured */
    uint32_t want = 0x70000000u;
    uint32_t got = gvalloc(want, 0x10000);
    CHECK(got == want, "gvalloc(%08x) returned %08x instead of the requested address", want, got);
    uint32_t other = gvalloc(0, 0x10000);
    CHECK(other && other != want, "gvalloc(0) collided with the explicit reservation");
    gvfree(want);
    CHECK(gvalloc(want, 0x10000) == want, "gvalloc did not reuse a freed reservation");

    if (failures) { fprintf(stderr, "%d check(s) failed\n", failures); return 1; }
    printf("dispatch_cache_test: all checks passed\n");
    return 0;
}
