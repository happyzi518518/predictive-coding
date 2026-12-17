"""Euler simulation of the explicit value and prediction-error populations."""

import ctypes as ct
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_ivec = np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS")
_vec = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")


class LocalPC:
    def __init__(self, dims, edges, activation, rng, use_bias=False, independent=False):
        self.dims = list(dims)
        self.edges = list(edges)
        self.offsets = np.asarray([0, *np.cumsum(dims)], dtype=np.int32)
        self.source, self.target = np.ascontiguousarray(np.asarray(edges, dtype=np.int32).T)
        self.kinds = np.asarray(activation, dtype=np.int32)
        self.weights = np.concatenate([
            rng.normal(size=dims[a]*dims[b]) / (2*np.sqrt(dims[a]))
            for a,b in edges
        ])
        self.bias = np.zeros(sum(dims))
        self.feedback = (np.concatenate([rng.normal(size=dims[a]*dims[b])/(2*np.sqrt(dims[b]))
                         for a,b in edges]) if independent else self.weights.copy())
        self.use_bias = use_bias
        library = ct.CDLL(str(HERE/"dynamics.dll"))
        self.evolve = library.evolve
        self.evolve.argtypes = [ct.c_int,ct.c_int,*([_ivec]*5),ct.c_int,
                                *([ct.c_double]*4),*([_vec]*5),ct.c_int,ct.c_int]
        self.evolve.restype = None

    def layer(self, array, p):
        return array[...,self.offsets[p]:self.offsets[p+1]]

    def matrices(self):
        start = 0
        for a,b in self.edges:
            end = start + self.dims[a]*self.dims[b]
            yield self.weights[start:end].reshape(self.dims[b],self.dims[a])
            start = end

    def new(self, rng, sigma, normal_errors=True, batch=None):
        size=len(self.bias) if batch is None else (batch,len(self.bias))
        val = rng.normal(size=size)*sigma
        err = rng.normal(size=size)*sigma if normal_errors else np.zeros_like(val)
        return val,err

    def run(self, state, clamp, steps, dt, tau, gamma=1., wd=0., ad=0., train=False):
        val,err = state
        if val.shape!=err.shape or val.shape[-1]!=self.offsets[-1]:
            raise ValueError("Value and error states must have the same network shape")
        fixed = np.zeros(len(self.dims),dtype=np.int32)
        for p,v in clamp.items():
            self.layer(val,p)[:] = v
            fixed[p] = 1
        self.evolve(len(self.dims),len(self.edges),self.offsets,self.source,self.target,self.kinds,
                    fixed,steps,dt/tau,dt/gamma if train else 0.,wd,ad,
                    val.ravel(),err.ravel(),self.weights,self.feedback,self.bias,int(self.use_bias),
                    len(val) if val.ndim==2 else 1)
        if not np.isfinite(val).all() or not np.isfinite(err).all() or not np.isfinite(self.weights).all():
            raise FloatingPointError("Non-finite PC trajectory")
        return state

    def residual(self, val):
        pred = np.broadcast_to(self.bias,val.shape).copy()
        seen = set()
        for (a,b),w in zip(self.edges,self.matrices()):
            v=self.layer(val,a)
            curve=self.kinds[a]
            f=np.tanh(v) if curve==1 else np.maximum(v,0.) if curve==2 else v
            self.layer(pred,b)[:] += f @ w.T
            seen.add(b)
        return np.concatenate([self.layer(val-pred,p) for p in sorted(seen)],axis=-1)

    def save(self, path):
        np.savez_compressed(path, weights=self.weights,feedback=self.feedback,bias=self.bias,
                            dims=self.dims,edges=self.edges,activation=self.kinds)


def mnist(data_dir, train):
    import gzip
    prefix = "train" if train else "t10k"
    images = gzip.decompress((data_dir/f"{prefix}-images-idx3-ubyte.gz").read_bytes())
    labels = gzip.decompress((data_dir/f"{prefix}-labels-idx1-ubyte.gz").read_bytes())
    count, rows, cols = np.frombuffer(images[:16],dtype=">u4")[1:]
    x = np.frombuffer(images[16:],dtype=np.uint8).reshape(count,rows*cols)
    y = np.frombuffer(labels[8:],dtype=np.uint8)
    assert len(x)==len(y)
    return x.astype(np.float64)/255, y
