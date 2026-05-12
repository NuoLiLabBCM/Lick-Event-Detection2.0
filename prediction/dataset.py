from pathlib import Path
import numpy as np
import torch

from torch.utils.data import Dataset


# -------------------------
# Datasets
# -------------------------

class FrameDatasetU8(Dataset):
    def __init__(self, frames_path: Path, H: int, W: int, C: int, total_frames: int):
        self.frames_path = Path(frames_path)
        self.H, self.W, self.C = H, W, C
        self.N = int(total_frames)
        self.frames = np.memmap(self.frames_path, dtype=np.uint8, mode="r", shape=(self.N, self.H, self.W, self.C))

    def __len__(self): return self.N

    def __getitem__(self, idx):
        x = self.frames[int(idx)]  
        if self.C == 1:
            x2 = np.array(x[..., 0], copy=True, order="C")       # (H,W) uint8
            x2 = x2[None, ...]                                   # (1,H,W)
        else:
            x2 = np.array(np.transpose(x, (2, 0, 1)), copy=True, order="C")  # (3,H,W)
        return torch.from_numpy(x2)  # uint8


class SeqFeatureDataset(Dataset):
    def __init__(self, feat_path: Path, seq_start_path: Path, N_frames: int, seq_len: int):
        self.feat_path = Path(feat_path)
        self.seq_start_path = Path(seq_start_path)
        self.Nf = int(N_frames)
        self.L = int(seq_len)

        self.seq_start = np.memmap(self.seq_start_path, dtype=np.uint64, mode="r")
        self.Ns = int(len(self.seq_start))
        # (Nf,256) float16
        self.feat = np.memmap(self.feat_path, dtype=np.float16, mode="r", shape=(self.Nf, 256))

    def __len__(self): return self.Ns

    def __getitem__(self, idx):
        s0 = int(self.seq_start[int(idx)])
        e0 = s0 + self.L
        if e0 > self.Nf:
            e0 = self.Nf
            s0 = max(0, e0 - self.L)
        block = self.feat[s0:e0]  # (L,256) view
        arr = np.array(block, copy=True, order="C")
        return torch.from_numpy(arr)  # float16



