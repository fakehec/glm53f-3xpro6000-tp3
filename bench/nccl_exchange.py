#!/usr/bin/env python3
"""NCCL alone, one process a GPU as the engine runs it: the patterns a tensor-parallel prompt pass can use, timed.

Usage: nccl_exchange.py LIBNCCL_SO 0,1,2        (no model needed; about 200 MiB of each GPU for NCCL and the buffers x2)
Sizes are the engine's: one third of a 2,048-row prompt chunk of GLM-5.3-Flash. Timed, contents not checked.
Set NCCL_MIN_P2P_NCHANNELS / NCCL_MAX_P2P_NCHANNELS in the environment to compare channel counts.
"""
import ctypes as C, multiprocessing as mp, os, sys, time
GPUS = sys.argv[2].split(",")
LIB = sys.argv[1]
N = len(GPUS)


class Uid(C.Structure):
    _fields_ = [("b", C.c_char * 128)]


def rank(r, conns):
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join([GPUS[r]] + [g for i, g in enumerate(GPUS) if i != r])
    cu, nc = C.CDLL("libcuda.so.1"), C.CDLL(LIB)

    def ck(e, w):
        if e: raise RuntimeError("%s -> %d" % (w, e))
    dev, ctx, st = C.c_int(), C.c_void_p(), C.c_void_p()
    ck(cu.cuInit(0), "init"); ck(cu.cuDeviceGet(C.byref(dev), 0), "dev")
    ck(cu.cuDevicePrimaryCtxRetain(C.byref(ctx), dev), "ctx"); ck(cu.cuCtxSetCurrent(ctx), "cur")
    ck(cu.cuStreamCreate(C.byref(st), 1), "stream")
    uid = Uid()
    if r == 0:
        ck(nc.ncclGetUniqueId(C.byref(uid)), "uid")
        for c in conns[1:]: c[0].send_bytes(bytes(uid))
    else:
        uid = Uid.from_buffer_copy(conns[r][1].recv_bytes())
    comm = C.c_void_p()
    nc.ncclCommInitRank.argtypes = [C.c_void_p, C.c_int, Uid, C.c_int]
    ck(nc.ncclCommInitRank(C.byref(comm), N, uid, r), "comm")
    nc.ncclAllGather.argtypes = [C.c_uint64, C.c_uint64, C.c_size_t, C.c_int, C.c_void_p, C.c_void_p]
    for f in (nc.ncclSend, nc.ncclRecv): f.argtypes = [C.c_uint64, C.c_size_t, C.c_int, C.c_int, C.c_void_p, C.c_void_p]
    M = 16 << 20
    a, b = C.c_uint64(), C.c_uint64()
    ck(cu.cuMemAlloc_v2(C.byref(a), C.c_size_t(M * N)), "alloc"); ck(cu.cuMemAlloc_v2(C.byref(b), C.c_size_t(M * N)), "alloc")
    ck(cu.cuMemsetD32_v2(a, 0x1111 * (r + 1), C.c_size_t(M * N // 4)), "set")
    sync = lambda: ck(cu.cuStreamSynchronize(st), "sync")

    def gather(n):
        ck(nc.ncclAllGather(a.value, b.value, n, 0, comm, st), "gather")

    def split(n):
        ck(nc.ncclGroupStart(), "gs")
        for p in range(N):
            if p == r: continue
            ck(nc.ncclSend(a.value + p * n, n, 0, p, comm, st), "send"); ck(nc.ncclRecv(b.value + p * n, n, 0, p, comm, st), "recv")
        ck(nc.ncclGroupEnd(), "ge")
    S = lambda src, n, p: ck(nc.ncclSend(src, n, 0, p, comm, st), "send")
    R = lambda dst, n, p: ck(nc.ncclRecv(dst, n, 0, p, comm, st), "recv")

    def grp(*fs):
        ck(nc.ncclGroupStart(), "gs")
        for f in fs: f()
        ck(nc.ncclGroupEnd(), "ge")

    def turns(n):  # one peer a group: step s sends to rank + s and receives from rank - s
        for s in range(1, N):
            to, fr = (r + s) % N, (r - s) % N
            grp(lambda: S(a.value + to * n, n, to), lambda: R(b.value + fr * n, n, fr))

    P, G, F = 3728 << 10, 1864 << 10, 11184 << 10  # a rank's rows of a partial; of the glued rows; a whole partial
    tests = [("all-gather, whole partials", gather, F), ("send/recv, all peers in one group", split, P), ("send/recv, one peer a group", turns, P),
             ("all-gather, glued rows", gather, G), ("one peer a group, glued rows", turns, G)]
    for name, f, n in tests:
        for _ in range(3): f(n)
        sync(); t = time.perf_counter()
        for _ in range(60): f(n)
        sync(); ms = (time.perf_counter() - t) * 1000 / 60
        if r == 0: print("%-36s %7.3f ms" % (name, ms), flush=True)
    os._exit(0)


if __name__ == "__main__":
    mp.set_start_method("fork")
    conns = [mp.Pipe()[::-1] for _ in range(N)]
    ps = [mp.Process(target=rank, args=(r, conns)) for r in range(N)]
    [p.start() for p in ps]; [p.join(50) for p in ps]
    for p in ps:
        if p.is_alive(): print("hung", p.pid); p.kill()
