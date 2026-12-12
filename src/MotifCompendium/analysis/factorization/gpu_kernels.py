"""CUDA kernels for the batched solver's inner loops (CuPy only).

On a GPU, launching the many tiny element-wise operations of a FISTA
iteration -- not arithmetic -- dominates.  Here each inner solve is one
launch, with one thread block per batch element (region x restart):

``astep_loop``
    the whole A-step: threads take the rows (gradient ``y G - r``, step, exact
    sort-based simplex projection, padded-row mask, the row's objective
    ``a (a G - 2 r)^T``); a shared-memory reduction gives the element's
    objective each iteration, and the block runs FISTA's adaptive restarts,
    best-iterate tracking and convergence test itself.
``nnls_loop``
    the whole NNLS B-step the same way, threads taking the columns of ``B``.
``proj_step``
    one projection of every row (used for the starting point).

They compute what the NumPy kernels in :mod:`MotifCompendium.analysis.factorization.batched` compute, element
by element; results differ only by rounding order (objective sums run in
float64).  ``M`` is limited to ``MAX_M``.
"""

from __future__ import annotations

from functools import lru_cache

MAX_M = 32

_PROJ_STEP = r"""
extern "C" __global__
void proj_step(const T* __restrict__ Y, const T* __restrict__ G, const T* __restrict__ Rm,
               const double* __restrict__ step, const T* __restrict__ mask,
               T* __restrict__ out, double* __restrict__ rowobj,
               const long long n_rows, const int N, const int M, const int S,
               const int has_mask, const int do_step)
{
    long long t = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (t >= n_rows) return;
    long long e = t / N;            // batch element (region * S + restart)
    int i = (int)(t % N);           // row within the element
    const T* y = Y + t * M;
    const T* r = Rm + t * M;
    const T* g = G + e * (long long)M * M;
    T z[MAXM], u[MAXM];
    if (do_step) {
        double st = step[e];
        for (int j = 0; j < M; ++j) {
            T acc = (T)0;
            for (int k = 0; k < M; ++k) acc += y[k] * g[k * M + j];
            z[j] = y[j] - (T)st * (acc - r[j]);
        }
    } else {
        for (int j = 0; j < M; ++j) z[j] = y[j];
    }
    // exact Euclidean projection onto the simplex (shift-invariant: subtract max first)
    T vmax = z[0];
    for (int j = 1; j < M; ++j) if (z[j] > vmax) vmax = z[j];
    if (vmax > (T)2 || vmax < (T)-2) {
        for (int j = 0; j < M; ++j) z[j] -= vmax;
    }
    for (int j = 0; j < M; ++j) u[j] = z[j];
    for (int j = 1; j < M; ++j) {          // insertion sort, descending
        T v = u[j]; int k = j - 1;
        while (k >= 0 && u[k] < v) { u[k + 1] = u[k]; --k; }
        u[k + 1] = v;
    }
    T cs = (T)0, theta = (T)0;
    for (int j = 0; j < M; ++j) {
        cs += u[j];
        T cssv = cs - (T)1;
        if (u[j] - cssv / (T)(j + 1) > (T)0) theta = cssv / (T)(j + 1);
    }
    T sum = (T)0;
    for (int j = 0; j < M; ++j) { z[j] = z[j] - theta > (T)0 ? z[j] - theta : (T)0; sum += z[j]; }
    bool keep = !has_mask || mask[(e / S) * N + i] > (T)0;
    T* o = out + t * M;
    double obj = 0.0;
    for (int j = 0; j < M; ++j) {
        T a = keep ? z[j] / sum : (T)0;
        o[j] = a;
        z[j] = a;
    }
    if (keep) {
        for (int j = 0; j < M; ++j) {
            double ag = 0.0;
            for (int k = 0; k < M; ++k) ag += (double)z[k] * (double)g[k * M + j];
            obj += (double)z[j] * (ag - 2.0 * (double)r[j]);
        }
    }
    rowobj[t] = obj;
}
"""


def _ctype(dtype) -> str:
    import numpy as np

    return {np.dtype("float64"): "double", np.dtype("float32"): "float"}[
        np.dtype(dtype)
    ]


@lru_cache(maxsize=None)
def _kernel(name: str, ctype: str):
    import cupy

    src = {"proj_step": _PROJ_STEP}[name]
    src = f"#define MAXM {MAX_M}\ntypedef {ctype} T;\n" + src
    return cupy.RawKernel(src, name)


def _launch(kernel, n: int, args) -> None:
    threads = 128
    blocks = (n + threads - 1) // threads
    if blocks:
        kernel((blocks,), (threads,), args)


def proj_step(Y, G, Rm, step, mask, S: int, do_step: bool = True):
    """Fused projected-gradient step on rows; returns ``(A_new, row_objective)``.

    ``Y``, ``Rm``: ``(E, N, M)``; ``G``: ``(E, M, M)``; ``step``: ``(E,)`` float64;
    ``mask``: ``(R, N)`` or None (``E = R * S``).  ``row_objective`` sums to
    ``<A, A G> - 2 <A, Rm>`` per element.  With ``do_step=False`` ``Y`` is only
    projected (and its objective returned).
    """
    import cupy
    import numpy as np

    E, N, M = Y.shape
    Y = cupy.ascontiguousarray(Y)
    G = cupy.ascontiguousarray(G)
    Rm = cupy.ascontiguousarray(Rm)
    out = cupy.empty_like(Y)
    rowobj = cupy.empty((E, N), dtype=cupy.float64)
    has_mask = mask is not None
    m = (
        cupy.ascontiguousarray(mask.astype(Y.dtype))
        if has_mask
        else cupy.empty((1,), Y.dtype)
    )
    k = _kernel("proj_step", _ctype(Y.dtype))
    _launch(
        k,
        E * N,
        (
            Y,
            G,
            Rm,
            cupy.ascontiguousarray(step, dtype=cupy.float64),
            m,
            out,
            rowobj,
            np.int64(E * N),
            np.int32(N),
            np.int32(M),
            np.int32(S),
            np.int32(has_mask),
            np.int32(do_step),
        ),
    )
    return out, rowobj.sum(axis=-1)


# --------------------------------------------------------------------------- #
# persistent kernels: one thread block per batch element runs the whole inner
# FISTA loop (all iterations, adaptive restarts, convergence) -- one launch
# per A-step / B-step instead of tens per iteration, and no host syncs
# --------------------------------------------------------------------------- #
_BLOCK = 128

_COMMON = r"""
__device__ double block_sum(double v, double* sh) {
    int tid = threadIdx.x;
    sh[tid] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sh[tid] += sh[tid + s];
        __syncthreads();
    }
    double r = sh[0];
    __syncthreads();
    return r;
}

// project one row: dst = P_simplex(src - st * (src G - r)) (or of src itself),
// zeroed when !keep; returns the row's objective a (a G - 2 r)^T
__device__ double proj_row(const T* src, const T* g, const T* r, T st, int M,
                           bool do_step, bool keep, T* dst) {
    T z[MAXM], u[MAXM];
    if (do_step) {
        for (int j = 0; j < M; ++j) {
            T acc = (T)0;
            for (int k = 0; k < M; ++k) acc += src[k] * g[k * M + j];
            z[j] = src[j] - st * (acc - r[j]);
        }
    } else {
        for (int j = 0; j < M; ++j) z[j] = src[j];
    }
    T vmax = z[0];
    for (int j = 1; j < M; ++j) if (z[j] > vmax) vmax = z[j];
    if (vmax > (T)2 || vmax < (T)-2) {
        for (int j = 0; j < M; ++j) z[j] -= vmax;
    }
    for (int j = 0; j < M; ++j) u[j] = z[j];
    for (int j = 1; j < M; ++j) {
        T v = u[j]; int k = j - 1;
        while (k >= 0 && u[k] < v) { u[k + 1] = u[k]; --k; }
        u[k + 1] = v;
    }
    T cs = (T)0, theta = (T)0;
    for (int j = 0; j < M; ++j) {
        cs += u[j];
        T cssv = cs - (T)1;
        if (u[j] - cssv / (T)(j + 1) > (T)0) theta = cssv / (T)(j + 1);
    }
    T sum = (T)0;
    for (int j = 0; j < M; ++j) { z[j] = z[j] - theta > (T)0 ? z[j] - theta : (T)0; sum += z[j]; }
    for (int j = 0; j < M; ++j) { z[j] = keep ? z[j] / sum : (T)0; dst[j] = z[j]; }
    double obj = 0.0;
    if (keep) {
        for (int j = 0; j < M; ++j) {
            double ag = 0.0;
            for (int k = 0; k < M; ++k) ag += (double)z[k] * (double)g[k * M + j];
            obj += (double)z[j] * (ag - 2.0 * (double)r[j]);
        }
    }
    return obj;
}

__device__ double row_obj(const T* a, const T* g, const T* r, int M) {
    double obj = 0.0;
    for (int j = 0; j < M; ++j) {
        double ag = 0.0;
        for (int k = 0; k < M; ++k) ag += (double)a[k] * (double)g[k * M + j];
        obj += (double)a[j] * (ag - 2.0 * (double)r[j]);
    }
    return obj;
}
"""

_ASTEP_LOOP = r"""
extern "C" __global__
void astep_loop(const T* __restrict__ Rm, const T* __restrict__ G,
                const double* __restrict__ sq, const double* __restrict__ step,
                const unsigned char* __restrict__ bad, const T* __restrict__ mask,
                T* A, T* Y, T* Ab, T* An,
                double* __restrict__ f_out, long long* __restrict__ n_iter_out,
                unsigned char* __restrict__ conv_out,
                const int N, const int M, const int S, const int has_mask,
                const int max_iter, const double tol, const int monotone)
{
    __shared__ double sh[BLOCK];
    long long e = blockIdx.x;
    long long off = e * (long long)N * M;
    const T* g = G + e * (long long)M * M;
    const T* R = Rm + off;
    T* a = A + off; T* y = Y + off; T* ab = Ab + off; T* an = An + off;
    const T* mrow = has_mask ? mask + (e / S) * (long long)N : (const T*)0;
    T st = (T)step[e];
    double part = 0.0;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        part += row_obj(a + (long long)i * M, g, R + (long long)i * M, M);
        for (int j = 0; j < M; ++j) {
            y[(long long)i * M + j] = a[(long long)i * M + j];
            ab[(long long)i * M + j] = a[(long long)i * M + j];
        }
    }
    double f_cur = sq[e] + block_sum(part, sh);
    double f_best = f_cur, t = 1.0, scale = fmax(fabs(f_cur), 1e-30);
    long long n_iter = 0;
    bool converged = false;
    bool active = !bad[e];
    for (int it = 1; it <= max_iter && active; ++it) {
        part = 0.0;
        for (int i = threadIdx.x; i < N; i += blockDim.x) {
            bool keep = !has_mask || mrow[i] > (T)0;
            part += proj_row(y + (long long)i * M, g, R + (long long)i * M, st, M, true,
                             keep, an + (long long)i * M);
        }
        double f_new = sq[e] + block_sum(part, sh);
        bool rs = f_new > f_cur;                 // adaptive restart: drop momentum
        if (rs) {
            part = 0.0;
            for (int i = threadIdx.x; i < N; i += blockDim.x) {
                bool keep = !has_mask || mrow[i] > (T)0;
                part += proj_row(a + (long long)i * M, g, R + (long long)i * M, st, M, true,
                                 keep, an + (long long)i * M);
            }
            f_new = sq[e] + block_sum(part, sh);
        }
        double t_new = 0.5 * (1.0 + sqrt(1.0 + 4.0 * t * t));
        T coef = (T)((t - 1.0) / t_new);
        double rel = (f_cur - f_new) / scale;
        bool better = f_new < f_best;
        for (int i = threadIdx.x; i < N; i += blockDim.x) {
            for (int j = 0; j < M; ++j) {
                long long q = (long long)i * M + j;
                T nw = an[q], old = a[q];
                y[q] = rs ? nw : nw + coef * (nw - old);
                a[q] = nw;
                if (better) ab[q] = nw;
            }
        }
        t = rs ? 1.0 : t_new;
        if (better) f_best = f_new;
        f_cur = f_new;
        n_iter = it;
        if (rel >= 0.0 && rel < tol) { converged = true; active = false; }
    }
    bool use_best = monotone && !(f_cur < f_best);
    if (use_best) {
        for (int i = threadIdx.x; i < N; i += blockDim.x)
            for (int j = 0; j < M; ++j) a[(long long)i * M + j] = ab[(long long)i * M + j];
    }
    if (threadIdx.x == 0) {
        f_out[e] = bad[e] ? fmax(f_cur, 0.0) : (use_best ? f_best : f_cur);
        n_iter_out[e] = n_iter;
        conv_out[e] = (converged || bad[e]) ? 1 : 0;
    }
}
"""

_NNLS_LOOP = r"""
__device__ double col_obj(const T* b, const T* g, const T* c, int M, int D) {
    double obj = 0.0;
    for (int k = 0; k < M; ++k) {
        double gb = 0.0;
        for (int l = 0; l < M; ++l) gb += (double)g[k * M + l] * (double)b[(long long)l * D];
        obj += (double)b[(long long)k * D] * (gb - 2.0 * (double)c[(long long)k * D]);
    }
    return obj;
}

// dst column = max(src - hs * 2 (G src - c), 0); returns its objective
__device__ double nnls_col(const T* src, const T* g, const T* c, T hs, int M, int D, T* dst) {
    T b[MAXM];
    for (int k = 0; k < M; ++k) {
        T acc = (T)0;
        for (int l = 0; l < M; ++l) acc += g[k * M + l] * src[(long long)l * D];
        T v = src[(long long)k * D] - hs * ((T)2 * (acc - c[(long long)k * D]));
        b[k] = v > (T)0 ? v : (T)0;
    }
    double obj = 0.0;
    for (int k = 0; k < M; ++k) {
        double gb = 0.0;
        for (int l = 0; l < M; ++l) gb += (double)g[k * M + l] * (double)b[l];
        obj += (double)b[k] * (gb - 2.0 * (double)c[(long long)k * D]);
        dst[(long long)k * D] = b[k];
    }
    return obj;
}

extern "C" __global__
void nnls_loop(const T* __restrict__ G, const T* __restrict__ C,
               const double* __restrict__ half_step, const unsigned char* __restrict__ bad,
               const double* __restrict__ scale_in,
               T* B, T* Y, T* Bn, const int M, const int D, const int max_iter,
               const double tol)
{
    __shared__ double sh[BLOCK];
    long long e = blockIdx.x;
    long long off = e * (long long)M * D;
    const T* g = G + e * (long long)M * M;
    const T* c = C + off;
    T* b = B + off; T* y = Y + off; T* bn = Bn + off;
    T hs = (T)half_step[e];
    double part = 0.0;
    for (int j = threadIdx.x; j < D; j += blockDim.x) {
        part += col_obj(b + j, g, c + j, M, D);
        for (int k = 0; k < M; ++k) y[(long long)k * D + j] = b[(long long)k * D + j];
    }
    double f_cur = block_sum(part, sh);
    double t = 1.0, scale = scale_in[e] > 0.0 ? scale_in[e] : fmax(fabs(f_cur), 1e-30);
    bool active = !bad[e];
    for (int it = 0; it < max_iter && active; ++it) {
        part = 0.0;
        for (int j = threadIdx.x; j < D; j += blockDim.x)
            part += nnls_col(y + j, g, c + j, hs, M, D, bn + j);
        double f_new = block_sum(part, sh);
        bool rs = f_new > f_cur;
        if (rs) {
            part = 0.0;
            for (int j = threadIdx.x; j < D; j += blockDim.x)
                part += nnls_col(b + j, g, c + j, hs, M, D, bn + j);
            f_new = block_sum(part, sh);
        }
        double t_new = 0.5 * (1.0 + sqrt(1.0 + 4.0 * t * t));
        T coef = (T)((t - 1.0) / t_new);
        double rel = (f_cur - f_new) / scale;
        for (int j = threadIdx.x; j < D; j += blockDim.x) {
            for (int k = 0; k < M; ++k) {
                long long q = (long long)k * D + j;
                T nw = bn[q], old = b[q];
                y[q] = rs ? nw : nw + coef * (nw - old);
                b[q] = nw;
            }
        }
        t = rs ? 1.0 : t_new;
        f_cur = f_new;
        if (rel >= 0.0 && rel < tol) active = false;
    }
    for (int j = threadIdx.x; j < D; j += blockDim.x)
        for (int k = 0; k < M; ++k) {
            long long q = (long long)k * D + j;
            T v = b[q] > (T)0 ? b[q] : (T)0;
            b[q] = bad[e] ? (T)0 : v;
        }
}
"""


@lru_cache(maxsize=None)
def _loop_kernel(name: str, ctype: str):
    import cupy

    body = {"astep_loop": _ASTEP_LOOP, "nnls_loop": _NNLS_LOOP}[name]
    src = (
        f"#define MAXM {MAX_M}\n#define BLOCK {_BLOCK}\ntypedef {ctype} T;\n"
        + _COMMON
        + body
    )
    return cupy.RawKernel(src, name)


def astep_loop(
    A0,
    Rm,
    G,
    sq,
    step,
    bad,
    mask,
    S: int,
    *,
    max_iter: int,
    tol: float,
    monotone: bool = True,
):
    """The whole A-step FISTA loop for ``E`` elements, one block each.

    ``A0`` ``(E, N, M)`` must already be projected and masked.  Returns
    ``(A, objective, n_iter, converged)``.
    """
    import cupy
    import numpy as np

    E, N, M = A0.shape
    A = cupy.ascontiguousarray(A0).copy()
    Y = cupy.empty_like(A)
    Ab = cupy.empty_like(A)
    An = cupy.empty_like(A)
    f = cupy.empty(E, dtype=cupy.float64)
    n_iter = cupy.empty(E, dtype=cupy.int64)
    conv = cupy.empty(E, dtype=cupy.uint8)
    if E == 0:
        return A, f, n_iter, conv.astype(bool)
    has_mask = mask is not None
    m = (
        cupy.ascontiguousarray(mask.astype(A.dtype))
        if has_mask
        else cupy.empty((1,), A.dtype)
    )
    k = _loop_kernel("astep_loop", _ctype(A.dtype))
    k(
        (E,),
        (_BLOCK,),
        (
            cupy.ascontiguousarray(Rm),
            cupy.ascontiguousarray(G),
            cupy.ascontiguousarray(sq, dtype=cupy.float64),
            cupy.ascontiguousarray(step, dtype=cupy.float64),
            cupy.ascontiguousarray(bad, dtype=cupy.uint8),
            m,
            A,
            Y,
            Ab,
            An,
            f,
            n_iter,
            conv,
            np.int32(N),
            np.int32(M),
            np.int32(S),
            np.int32(has_mask),
            np.int32(max_iter),
            np.float64(tol),
            np.int32(bool(monotone)),
        ),
    )
    return A, f, n_iter, conv.astype(bool)


def nnls_loop(B0, G, C, half_step, bad, *, scale=None, max_iter: int, tol: float):
    """The whole NNLS FISTA loop for ``E`` elements, one block each.

    ``B0`` ``(E, M, D)`` must already be clipped at zero.  Returns ``B``.
    """
    import cupy
    import numpy as np

    E, M, D = B0.shape
    B = cupy.ascontiguousarray(B0).copy()
    if E == 0:
        return B
    Y = cupy.empty_like(B)
    Bn = cupy.empty_like(B)
    sc = (
        cupy.zeros(E, dtype=cupy.float64)
        if scale is None
        else cupy.ascontiguousarray(scale, dtype=cupy.float64)
    )
    k = _loop_kernel("nnls_loop", _ctype(B.dtype))
    k(
        (E,),
        (_BLOCK,),
        (
            cupy.ascontiguousarray(G),
            cupy.ascontiguousarray(C),
            cupy.ascontiguousarray(half_step, dtype=cupy.float64),
            cupy.ascontiguousarray(bad, dtype=cupy.uint8),
            sc,
            B,
            Y,
            Bn,
            np.int32(M),
            np.int32(D),
            np.int32(max_iter),
            np.float64(tol),
        ),
    )
    return B
