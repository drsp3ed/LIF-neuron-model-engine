"""Convert Shiu's completeness CSV + connectivity parquet into a FlyDog network file.

Binary layout (little endian):
    char[4]  magic = b"FLYB"
    uint32   version = 1
    int64    N              number of neurons
    int64    M              number of connections
    int64    ids[N]         FlyWire ID of each neuron, in Brian index order
    int64    indptr[N+1]    CSR row pointer, rows = presynaptic neuron
    int32    indices[M]     postsynaptic neuron index
    float32  weights[M]     signed synapse count ('Excitatory x Connectivity');
                            the engine multiplies by w_syn

Usage:
    python tools/convert_connectome.py COMPLETENESS.csv CONNECTIVITY.parquet OUT.bin
"""
import sys
import struct

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

MAGIC = b"FLYB"
VERSION = 1


def write_network(path, ids, pre, post, w):
    """Write a network file from per-connection arrays (any order)."""
    ids = np.asarray(ids, dtype=np.int64)
    n = len(ids)
    pre = np.asarray(pre, dtype=np.int64)
    post = np.asarray(post, dtype=np.int32)
    w = np.asarray(w, dtype=np.float32)
    m = len(pre)
    if m:
        if pre.min() < 0 or pre.max() >= n or post.min() < 0 or post.max() >= n:
            raise ValueError("connection index out of range")
    order = np.argsort(pre, kind="stable")  # keep file order inside each row
    counts = np.bincount(pre, minlength=n)
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<Iqq", VERSION, n, m))
        f.write(ids.tobytes())
        f.write(indptr.tobytes())
        f.write(post[order].tobytes())
        f.write(w[order].tobytes())
    return n, m


def main(path_comp, path_con, path_out):
    df_comp = pd.read_csv(path_comp, index_col=0)
    ids = df_comp.index.values.astype(np.int64)
    del df_comp

    cols = ["Presynaptic_Index", "Postsynaptic_Index", "Excitatory x Connectivity"]
    t = pq.read_table(path_con, columns=cols)
    pre = t.column(cols[0]).to_numpy()
    post = t.column(cols[1]).to_numpy().astype(np.int32)
    w = t.column(cols[2]).to_numpy().astype(np.float32)
    del t

    n, m = write_network(path_out, ids, pre, post, w)
    print(f"N = {n} neurons, M = {m} connections")
    print(f"weights: min {w.min():.0f}, max {w.max():.0f}, "
          f"excitatory {np.sum(w > 0)}, inhibitory {np.sum(w < 0)}, zero {np.sum(w == 0)}")
    print(f"wrote {path_out}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
