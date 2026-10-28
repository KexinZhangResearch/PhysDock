#!/usr/bin/env python
"""ESM2 per-residue embeddings of the protein chains of a system list, for the esm_dir option of the featuriser (PhysDock.data.FeatureConfig).

Every protein chain is embedded whole (the full input sequence of the chain, before any crop), one file per sequence: <out>/<md5>.npy, float16 [L, D], the
last layer of the model, the md5 that of the MSA features (md5("protein:" + sequence), the sequence from the CCD codes of the chain as the featuriser reads
it). Chains longer than the model's 1022 positions are embedded in overlapping windows (the overlap averaged). Existing files are skipped.

    python scripts/prepare/esm_embeddings.py --systems logs/lists/scale_5000.txt --data data/v1/train_val --model esm2_t12_35M_UR50D \\
        --out data/v1/esm2_t12_35M_UR50D
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from PhysDock.data.constants.PDBData import protein_letters_3to1_extended  # noqa: E402

from PhysDock.utils.io_utils import convert_md5_string, load_pkl  # noqa: E402

WINDOW, STRIDE = 1022, 511                  # ESM2: 1024 positions with BOS / EOS


def sequences(systems, data_dir):
    """{md5: sequence} of the protein chains (chain ids that are not digits, as the featuriser) of the systems"""
    out = {}
    for name in systems:
        data = load_pkl(os.path.join(data_dir, f"{name}.pkl.gz"))
        for chain_id, label in data.items():
            if chain_id.isdigit() or not len(label["ccds"]):
                continue
            seq = "".join(protein_letters_3to1_extended.get(ccd, "X") for ccd in label["ccds"])
            out[convert_md5_string(f"protein:{seq}")] = seq
    return out


@torch.no_grad()
def embed(model, alphabet, seq: str, device) -> np.ndarray:
    """[L, D] float32: the last layer, windows of WINDOW residues every STRIDE (the overlap averaged)"""
    conv = alphabet.get_batch_converter()
    L = len(seq)
    starts = [0] if L <= WINDOW else list(range(0, L - WINDOW, STRIDE)) + [L - WINDOW]
    acc, cnt = torch.zeros(L, model.embed_dim, device=device), torch.zeros(L, 1, device=device)
    for s in starts:
        _, _, tok = conv([("x", seq[s:s + WINDOW])])
        rep = model(tok.to(device), repr_layers=[model.num_layers])["representations"][model.num_layers][0, 1:-1].float()
        acc[s:s + rep.shape[0]] += rep
        cnt[s:s + rep.shape[0]] += 1
    return (acc / cnt).cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--systems", required=True, help="system list (names, whitespace separated)")
    ap.add_argument("--data", default="data/v1/train_val", help="directory of the system pickles")
    ap.add_argument("--model", default="esm2_t12_35M_UR50D", help="a model of esm.pretrained (esm2_t6_8M_UR50D, esm2_t12_35M_UR50D, esm2_t30_150M_UR50D, ...)")
    ap.add_argument("--out", required=True, help="output directory")
    a = ap.parse_args()
    import esm
    names = Path(a.systems).read_text().split()
    seqs = sequences(names, a.data)
    os.makedirs(a.out, exist_ok=True)
    todo = {m: s for m, s in seqs.items() if not os.path.exists(os.path.join(a.out, f"{m}.npy"))}
    print(f"{len(names)} systems, {len(seqs)} protein sequences, {len(todo)} to embed", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, alphabet = getattr(esm.pretrained, a.model)()
    model = model.eval().to(device)
    for i, (md5, seq) in enumerate(sorted(todo.items(), key=lambda kv: len(kv[1]))):
        e = embed(model, alphabet, seq, device)
        tmp = os.path.join(a.out, f".{md5}.tmp.npy")
        np.save(tmp, e.astype(np.float16))
        os.replace(tmp, os.path.join(a.out, f"{md5}.npy"))      # (atomic: an interrupted run leaves no partial file)
        if (i + 1) % 500 == 0:
            print(f"{i + 1} / {len(todo)}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
