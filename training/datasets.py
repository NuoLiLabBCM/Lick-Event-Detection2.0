import numpy as np
from torch.utils.data import Dataset, DataLoader, Sampler
import os
import torch
from pathlib import Path
from config_device import device

class MemmapSequenceDatasetU8(Dataset):
    def __init__(self, frames_path, seq_starts_path, seq_labels_path, H, W, C, seq_len):
        self.frames_path = str(frames_path)
        self.seq_starts_path = str(seq_starts_path)
        self.seq_labels_path = str(seq_labels_path)
        self.H, self.W, self.C = int(H), int(W), int(C)
        self.seq_len = int(seq_len)

        fb = os.path.getsize(self.frames_path)
        sb = os.path.getsize(self.seq_starts_path)
        lb = os.path.getsize(self.seq_labels_path)

        self.bytes_per_frame = np.dtype(np.uint8).itemsize * self.H * self.W * self.C
        self.total_frames = fb // self.bytes_per_frame
        nseq = sb // np.dtype(np.uint64).itemsize

        assert fb == self.total_frames * self.bytes_per_frame, "frames.dat size mismatch"
        assert sb == nseq * np.dtype(np.uint64).itemsize, "seq_starts size mismatch"
        assert lb == nseq * np.dtype(np.float32).itemsize, "seq_labels size mismatch"
        self.nseq = int(nseq)

        self._starts = np.memmap(self.seq_starts_path, dtype='uint64', mode='r', shape=(self.nseq,))
        self._labels = np.memmap(self.seq_labels_path, dtype='float32', mode='r', shape=(self.nseq,))

    def __len__(self): return self.nseq

    def __getitem__(self, idx):
        s = int(self._starts[idx])
        e = s + self.seq_len
        e = min(e, self.total_frames)
        L = max(0, e - s)
        if L <= 0:
            return torch.zeros((0, self.C, self.H, self.W), dtype=torch.uint8), torch.tensor(float(self._labels[idx]))

        offset_bytes = s * self.bytes_per_frame
        arr = np.memmap(self.frames_path, dtype='uint8', mode='r',
                        offset=offset_bytes, shape=(L, self.H, self.W, self.C))

        arr = np.asarray(arr).copy()                        # (L,H,W,C) uint8
        t = torch.from_numpy(arr).permute(0,3,1,2).contiguous()  # [L,C,H,W] uint8
        y = torch.tensor(float(self._labels[idx]), dtype=torch.float32)
        return t, y


def _build_pos_index_cache(labels_mm, N, th, cache_path, chunk=5_000_000):
  
    print(f"[Sampler] Building pos-index cache: {cache_path}")
    pos_chunks = []
    for start in range(0, N, chunk):
        end = min(N, start + chunk)
        arr = np.asarray(labels_mm[start:end])  # small view copy
        idx = np.flatnonzero(arr >= th)
        if idx.size:
            pos_chunks.append((idx + start).astype(np.int64, copy=False))
        if (start // chunk) % 20 == 0:
            print(f"[Sampler] scanned {start:,}/{N:,}")

    if pos_chunks:
        pos_idx = np.concatenate(pos_chunks)
    else:
        pos_idx = np.empty((0,), dtype=np.int64)

    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    np.save(cache_path, pos_idx)
    print(f"[Sampler] Pos cache saved: {cache_path} (count={pos_idx.size:,})")
    return pos_idx


def _build_neg_pool_cache(labels_mm, N, th, cache_path, target=2_000_000, seed=123, max_attempts=2_000_000):
  
    print(f"[Sampler] Building neg-pool cache: {cache_path} target={target:,}")
    rng = np.random.default_rng(seed)
    neg_idx = np.empty((target,), dtype=np.int64)
    filled = 0
    attempts = 0
    while filled < target and attempts < max_attempts:
        k = min(200_000, target - filled)
        cand = rng.integers(0, N, size=k, dtype=np.int64)
        lab = np.asarray(labels_mm[cand])
        keep = cand[lab < th]
        take = min(keep.size, target - filled)
        if take > 0:
            neg_idx[filled:filled+take] = keep[:take]
            filled += take
        attempts += k
        if filled and (filled % 500_000 == 0):
            print(f"[Sampler] neg pool filled {filled:,}/{target:,}")

    neg_idx = neg_idx[:filled]
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    np.save(cache_path, neg_idx)
    print(f"[Sampler] Neg pool saved: {cache_path} (count={neg_idx.size:,})")
    return neg_idx


class BalancedOnTheFlySampler(Sampler):
   
    def __init__(self, labels_memmap_path, total_len, batch_size, steps_per_epoch,
                 threshold=0.5, pos_fraction=0.5, seed=123, max_attempts=50,
                 allow_zero_pos=True,
                 pos_index_cache_path=None,
                 neg_pool_cache_path=None,
                 neg_pool_size=0,
                 scan_chunk=5_000_000):

        self.labels = np.memmap(labels_memmap_path, dtype='float32', mode='r')
        assert len(self.labels) == total_len
        self.N = int(total_len)
        self.batch = int(batch_size)
        self.steps = int(steps_per_epoch)
        self.th = float(threshold)
        self.pos_fraction = float(pos_fraction)
        self.rng = np.random.default_rng(seed)
        self.max_attempts = int(max_attempts)
        self.allow_zero_pos = bool(allow_zero_pos)

        self.pos_idx = None
        if pos_index_cache_path:
            if os.path.exists(pos_index_cache_path):
                self.pos_idx = np.load(pos_index_cache_path, mmap_mode='r')
                print(f"[Sampler] Loaded pos-index cache: {pos_index_cache_path} (count={len(self.pos_idx):,})")
            else:
                self.pos_idx = _build_pos_index_cache(
                    self.labels, self.N, self.th, pos_index_cache_path, chunk=scan_chunk
                )

        self.neg_pool = None
        if neg_pool_cache_path and neg_pool_size > 0:
            if os.path.exists(neg_pool_cache_path):
                self.neg_pool = np.load(neg_pool_cache_path, mmap_mode='r')
                print(f"[Sampler] Loaded neg-pool cache: {neg_pool_cache_path} (count={len(self.neg_pool):,})")
            else:
                self.neg_pool = _build_neg_pool_cache(
                    self.labels, self.N, self.th, neg_pool_cache_path,
                    target=int(neg_pool_size), seed=seed
                )

    def __len__(self):
        return self.steps * self.batch

    def __iter__(self):
        # convert fraction -> integer counts
        n_pos = int(round(self.batch * self.pos_fraction))
        if not self.allow_zero_pos:
            n_pos = max(1, n_pos)
        n_pos = max(0, min(self.batch, n_pos))
        n_neg = self.batch - n_pos

        for _ in range(self.steps):
            batch = np.empty(self.batch, dtype=np.int64)
            i = 0

            for _ in range(n_pos):
                batch[i] = self._draw_pos()
                i += 1
            for _ in range(n_neg):
                batch[i] = self._draw_neg()
                i += 1

            self.rng.shuffle(batch)
            for j in batch:
                yield int(j)

    def _draw_pos(self):
        if self.pos_idx is not None:
            if len(self.pos_idx) == 0:
                return int(self.rng.integers(0, self.N))
            k = int(self.rng.integers(0, len(self.pos_idx)))
            return int(self.pos_idx[k])

        for _ in range(self.max_attempts):
            idx = int(self.rng.integers(0, self.N))
            if self.labels[idx] >= self.th:
                return idx
        return int(self.rng.integers(0, self.N))

    def _draw_neg(self):
        if self.neg_pool is not None and len(self.neg_pool) > 0:
            k = int(self.rng.integers(0, len(self.neg_pool)))
            return int(self.neg_pool[k])

        for _ in range(self.max_attempts):
            idx = int(self.rng.integers(0, self.N))
            if self.labels[idx] < self.th:
                return idx
        return int(self.rng.integers(0, self.N))

class FixedRandomSubsetSampler(Sampler):
    def __init__(self, total_len, subset_size, seed=222):
        subset = min(int(subset_size), int(total_len))
        self.idx = np.random.default_rng(seed).choice(int(total_len), size=subset, replace=False)

    def __len__(self): return len(self.idx)
    def __iter__(self): return (int(i) for i in self.idx)


def calculate_pos_weight(data_path: Path):
    labels = np.fromfile(data_path, dtype=np.float32)
    neg_count = np.sum(labels == 0)
    pos_count = np.sum(labels == 1)

    if pos_count == 0:
        return torch.tensor([1.0]).to(device)

    # Calculate weight as ratio of negative to positive samples
    return torch.tensor([neg_count / pos_count]).to(device)

def datasetLoaders(args):
    train_ds = MemmapSequenceDatasetU8(args.train_frames, args.train_starts, args.train_labels, H=args.H, W=args.W, C=args.C, seq_len=args.seq_len)
    val_ds = MemmapSequenceDatasetU8(args.val_frames, args.val_starts, args.val_labels, H=args.H, W=args.W, C=args.C, seq_len=args.seq_len)

    # ---- Samplers ----
    labels_dir = str(Path(args.train_labels).resolve().parent)
    pos_cache = os.path.join(labels_dir, f"pos_idx_th{args.threshold:.2f}.npy")
    neg_cache = os.path.join(labels_dir, f"neg_pool2m_th{args.threshold:.2f}.npy")

    train_sampler = BalancedOnTheFlySampler(
        labels_memmap_path=args.train_labels, 
        total_len=len(train_ds), 
        batch_size=args.batch_size, 
        steps_per_epoch=args.steps_per_epoch, 
        threshold=args.threshold, 
        pos_fraction=args.pos_fraction, 
        seed=args.seed,
        max_attempts=50,
        allow_zero_pos=True,
        pos_index_cache_path=pos_cache,
        neg_pool_cache_path=neg_cache,
        neg_pool_size=2_000_000,
    )

    val_sampler = FixedRandomSubsetSampler(
        len(val_ds),
        subset_size=args.val_subset,
        seed=args.seed + 1
    )

    pin = (device.type == "cuda")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=train_sampler,
        num_workers=args.num_workers,
        prefetch_factor=(args.prefetch_factor if args.num_workers > 0 else None),
        pin_memory=pin,
        persistent_workers=(args.num_workers > 0),
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        sampler=val_sampler,
        num_workers=args.num_workers,
        prefetch_factor=(args.prefetch_factor if args.num_workers > 0 else None),
        pin_memory=pin,
        persistent_workers=(args.num_workers > 0),
    )    
    
    return train_loader, val_loader