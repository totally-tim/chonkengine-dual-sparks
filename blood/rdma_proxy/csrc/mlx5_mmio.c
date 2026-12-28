#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <errno.h>
#include <poll.h>
#include <stdint.h>
#include <unistd.h>

#if defined(__aarch64__)
#define MLX5_MMIO_WMB() __asm__ __volatile__("dsb st" ::: "memory")
#elif defined(__x86_64__)
#define MLX5_MMIO_WMB() __asm__ __volatile__("sfence" ::: "memory")
#else
#define MLX5_MMIO_WMB() __atomic_thread_fence(__ATOMIC_SEQ_CST)
#endif

uint64_t mlx5_load_acq_u64(uint64_t addr) {
    return __atomic_load_n((const volatile uint64_t*)(uintptr_t)addr, __ATOMIC_ACQUIRE);
}

uint32_t mlx5_load_acq_u32(uint64_t addr) {
    return __atomic_load_n((const volatile uint32_t*)(uintptr_t)addr, __ATOMIC_ACQUIRE);
}

void mlx5_store_rel_u64(uint64_t addr, uint64_t val) {
    __atomic_store_n((volatile uint64_t*)(uintptr_t)addr, val, __ATOMIC_RELEASE);
}

void mlx5_store_rel_u32(uint64_t addr, uint32_t val) {
    __atomic_store_n((volatile uint32_t*)(uintptr_t)addr, val, __ATOMIC_RELEASE);
}

void mlx5_ring_doorbell_u64(uint64_t dbrec_snd_addr, uint32_t dbrec_be, uint64_t bf_addr, uint64_t bf_val) {
    MLX5_MMIO_WMB();
    *(volatile uint32_t*)(uintptr_t)dbrec_snd_addr = dbrec_be;
    MLX5_MMIO_WMB();
    *(volatile uint64_t*)(uintptr_t)bf_addr = bf_val;
    MLX5_MMIO_WMB();
}

void mlx5_ring_doorbell_dual_u64(
    uint64_t dbrec_a, uint32_t dbrec_a_be, uint64_t bf_a, uint64_t bf_val_a,
    uint64_t dbrec_b, uint32_t dbrec_b_be, uint64_t bf_b, uint64_t bf_val_b
) {
    MLX5_MMIO_WMB();
    *(volatile uint32_t*)(uintptr_t)dbrec_a = dbrec_a_be;
    *(volatile uint32_t*)(uintptr_t)dbrec_b = dbrec_b_be;
    MLX5_MMIO_WMB();
    *(volatile uint64_t*)(uintptr_t)bf_a = bf_val_a;
    *(volatile uint64_t*)(uintptr_t)bf_b = bf_val_b;
    MLX5_MMIO_WMB();
}

void mlx5_ring_doorbell_bf64(uint64_t dbrec_snd_addr, uint32_t dbrec_be, uint64_t bf_addr, uint64_t wqe_addr) {
    MLX5_MMIO_WMB();
    *(volatile uint32_t*)(uintptr_t)dbrec_snd_addr = dbrec_be;
    MLX5_MMIO_WMB();
    const uint64_t* src    = (const uint64_t*)(uintptr_t)wqe_addr;
    volatile uint64_t* dst = (volatile uint64_t*)(uintptr_t)bf_addr;
    uint64_t s0 = src[0], s1 = src[1], s2 = src[2], s3 = src[3];
    uint64_t s4 = src[4], s5 = src[5], s6 = src[6], s7 = src[7];
    dst[0] = s0; dst[1] = s1; dst[2] = s2; dst[3] = s3;
    dst[4] = s4; dst[5] = s5; dst[6] = s6; dst[7] = s7;
    MLX5_MMIO_WMB();
}

void mlx5_ring_doorbell_dual_bf64(
    uint64_t dbrec_a, uint32_t dbrec_a_be, uint64_t bf_a, uint64_t wqe_a,
    uint64_t dbrec_b, uint32_t dbrec_b_be, uint64_t bf_b, uint64_t wqe_b
) {
    MLX5_MMIO_WMB();
    *(volatile uint32_t*)(uintptr_t)dbrec_a = dbrec_a_be;
    *(volatile uint32_t*)(uintptr_t)dbrec_b = dbrec_b_be;
    MLX5_MMIO_WMB();
    const uint64_t* sa    = (const uint64_t*)(uintptr_t)wqe_a;
    volatile uint64_t* da = (volatile uint64_t*)(uintptr_t)bf_a;
    uint64_t a0 = sa[0], a1 = sa[1], a2 = sa[2], a3 = sa[3];
    uint64_t a4 = sa[4], a5 = sa[5], a6 = sa[6], a7 = sa[7];
    da[0] = a0; da[1] = a1; da[2] = a2; da[3] = a3;
    da[4] = a4; da[5] = a5; da[6] = a6; da[7] = a7;
    const uint64_t* sb    = (const uint64_t*)(uintptr_t)wqe_b;
    volatile uint64_t* db = (volatile uint64_t*)(uintptr_t)bf_b;
    uint64_t b0 = sb[0], b1 = sb[1], b2 = sb[2], b3 = sb[3];
    uint64_t b4 = sb[4], b5 = sb[5], b6 = sb[6], b7 = sb[7];
    db[0] = b0; db[1] = b1; db[2] = b2; db[3] = b3;
    db[4] = b4; db[5] = b5; db[6] = b6; db[7] = b7;
    MLX5_MMIO_WMB();
}

void mlx5_cpu_yield(void) {
    usleep(50);
}

uint32_t mlx5_poll_peer_disconnected(int32_t fd) {
    if (fd < 0) {
        return 1u;
    }
    struct pollfd pfd;
    pfd.fd      = fd;
    pfd.events  = POLLRDHUP;
    pfd.revents = 0;
    const int n = poll(&pfd, 1, 0);
    if (n < 0 && errno == EINTR) {
        return 0u;
    }
    if (n < 0 || (pfd.revents & (POLLRDHUP | POLLHUP | POLLERR | POLLNVAL)) != 0) {
        return 1u;
    }
    return 0u;
}

static uint32_t g_test_sq_buf[4096];
uint64_t mlx5_test_sq_addr(void) {
    return (uint64_t)(uintptr_t)g_test_sq_buf;
}
