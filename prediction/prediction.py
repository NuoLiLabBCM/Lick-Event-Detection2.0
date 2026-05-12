from pathlib import Path
import numpy as np
import torch
from config_device import device
from dataset import FrameDatasetU8, SeqFeatureDataset
from tqdm import tqdm
from torch.utils.data import DataLoader

from model import TemporalModel, LSTMHead


def load_checkpoint_into_parts(ckpt_path: Path, in_channels: int, device: torch.device):
    full = TemporalModel(sequence_length=1, hidden_size=128, num_layers=2, freeze_cnn=False, in_channels=in_channels).to(device)

    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=True)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt

    missing, unexpected = full.load_state_dict(state, strict=False)
    if missing:
        print("[warn] missing keys:", missing[:10], "..." if len(missing) > 10 else "")
    if unexpected:
        print("[warn] unexpected keys:", unexpected[:10], "..." if len(unexpected) > 10 else "")

    head = LSTMHead(hidden_size=128, num_layers=2).to(device)
    head.lstm.load_state_dict(full.lstm.state_dict())
    head.fc.load_state_dict(full.fc.state_dict())
    return full.feature_extractor, head


def read_meta(memmap_dir: Path):
    meta = {}
    p = memmap_dir / "meta.txt"
    if p.exists():
        for line in p.read_text().splitlines():
            if "=" in line:
                k,v = line.split("=",1)
                meta[k.strip()] = v.strip()
    return meta

def build_seq_index(memmap_dir: Path, seq_len: int, stamp_policy: str, stride: int = 1, force: bool=False):
    assert stamp_policy in ("end","center")
    memmap_dir = Path(memmap_dir)
    meta = read_meta(memmap_dir)

    video_start_path = memmap_dir / "video_start.u64.dat"
    video_len_path   = memmap_dir / "video_len.u32.dat"
    if not video_start_path.exists() or not video_len_path.exists():
        raise FileNotFoundError("Expected video_start.u64.dat and video_len.u32.dat in memmap_dir")

    out_start = memmap_dir / f"seq_start_L{seq_len}_{stamp_policy}_s{stride}.u64.dat"
    out_rep   = memmap_dir / f"seq_rep_L{seq_len}_{stamp_policy}_s{stride}.u64.dat"
    out_vid   = memmap_dir / f"seq_vid_L{seq_len}_{stamp_policy}_s{stride}.u32.dat"

    if (not force) and out_start.exists() and out_rep.exists() and out_vid.exists():
        return out_start, out_rep, out_vid

    vstart = np.memmap(video_start_path, dtype=np.uint64, mode="r")
    vlen   = np.memmap(video_len_path, dtype=np.uint32, mode="r")
    V = len(vstart)

    total = 0
    for i in range(V):
        Lf = int(vlen[i])
        if Lf >= seq_len:
            total += 1 + (Lf - seq_len)//stride

    mm_start = np.memmap(out_start, dtype=np.uint64, mode="w+", shape=(total,))
    mm_rep   = np.memmap(out_rep,   dtype=np.uint64, mode="w+", shape=(total,))
    mm_vid   = np.memmap(out_vid,   dtype=np.uint32, mode="w+", shape=(total,))

    k = 0
    for vid in tqdm(range(V), desc="Building seq index"):
        base = int(vstart[vid])
        Lf = int(vlen[vid])
        if Lf < seq_len:
            continue
        nseq = 1 + (Lf - seq_len)//stride
        for j in range(nseq):
            s0 = base + j*stride
            mm_start[k] = s0
            if stamp_policy == "end":
                rep = s0 + (seq_len - 1)
            else:
                rep = s0 + (seq_len - 1)//2
            mm_rep[k] = rep
            mm_vid[k] = vid
            k += 1

    assert k == total
    mm_start.flush(); mm_rep.flush(); mm_vid.flush()
    return out_start, out_rep, out_vid


def hysteresis_threshold(prob: np.ndarray, high: float, low: float) -> np.ndarray:
    
    assert 0.0 <= low <= high <= 1.0
    out = np.zeros(prob.shape[0], dtype=np.uint8)
    on = False
    for i, p in enumerate(prob):
        if not on:
            if p >= high:
                on = True
                out[i] = 1
        else:
            if p < low:
                on = False
            else:
                out[i] = 1
    return out

def dilate_binary(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask.astype(np.uint8, copy=False)
    n = mask.shape[0]
    out = np.zeros(n, dtype=np.uint8)
    ones = np.flatnonzero(mask)
    for idx in ones:
        a = max(0, idx - radius)
        b = min(n, idx + radius + 1)
        out[a:b] = 1
    return out

def map_seq_prob_to_video_frames(memmap_dir: Path, out_dir: Path, seq_prob_path: Path,
                                 seq_rep_path: Path, seq_vid_path: Path, stamp_policy: str, seq_len: int,
                                 kernel: str = "delta_end", frame_threshold: float = 0.5, hysteresis_low: float = -1.0, dilate: int = 0):
   
    memmap_dir = Path(memmap_dir)
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    meta = read_meta(memmap_dir)
    N = int(meta.get("total_frames", "0"))
    V = int(meta.get("num_videos", "0"))

    vstart = np.memmap(memmap_dir/"video_start.u64.dat", dtype=np.uint64, mode="r")
    vlen   = np.memmap(memmap_dir/"video_len.u32.dat", dtype=np.uint32, mode="r")

    seq_prob = np.memmap(seq_prob_path, dtype=np.float16, mode="r")
    seq_rep  = np.memmap(seq_rep_path, dtype=np.uint64, mode="r")
    seq_vid  = np.memmap(seq_vid_path, dtype=np.uint32, mode="r")
    assert len(seq_prob) == len(seq_rep) == len(seq_vid)

    vid_bins = [[] for _ in range(len(vstart))]
    for i in range(len(seq_vid)):
        vid_bins[int(seq_vid[i])].append(i)

    for vid in tqdm(range(len(vstart)), desc="Saving per-video frame scores"):
        Lf = int(vlen[vid])
        if Lf <= 0: 
            continue
        scores = np.zeros(Lf, dtype=np.float32)
        wsum   = np.zeros(Lf, dtype=np.float32)

      
        if kernel == "delta_end":
            w = None
        elif kernel == "tri_end":
            K = int(seq_len)
            w = np.arange(1, K+1, dtype=np.float32)
            w = w / w.sum()
        elif kernel == "exp_end":
            K = int(seq_len)
            tau = 3
            j = np.arange(K, dtype=np.float32)
            w = np.exp(-(K-1-j)/tau)
            w = w / w.sum()
        else:
            raise ValueError("kernel must be delta_end|tri_end|exp_end")

        for si in vid_bins[vid]:
            p = float(seq_prob[si])
            rep_global = int(seq_rep[si])
            rep_local = rep_global - int(vstart[vid])
            if rep_local < 0 or rep_local >= Lf:
                continue
            if kernel == "delta_end":
                scores[rep_local] += p
                wsum[rep_local] += 1.0
            else:
                K = len(w)
                a = max(0, rep_local - (K-1))
                b = rep_local + 1
                k0 = (K - (b-a))
                scores[a:b] += p * w[k0:]
                wsum[a:b] += w[k0:]

        nz = wsum > 1e-12
        out = np.zeros_like(scores, dtype=np.float32)
        out[nz] = scores[nz] / wsum[nz]

        out_path = out_dir / f"video_{vid:06d}_frame_scores.f32.dat"
        out.astype(np.float32).tofile(out_path)

        th = float(frame_threshold)
        if hysteresis_low is not None and float(hysteresis_low) >= 0.0 and float(hysteresis_low) < th:
            bin_mask = hysteresis_threshold(out, high=th, low=float(hysteresis_low))
        else:
            bin_mask = (out >= th).astype(np.uint8)
        if int(dilate) > 0:
            bin_mask = dilate_binary(bin_mask, radius=int(dilate))
        bin_path = out_dir / f"video_{vid:06d}_frame_pred_thr{th:.2f}.u8.dat"
        bin_mask.tofile(bin_path)


def prediction(args):
   
    memmap_dir = Path(args.memmap_dir)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    meta = read_meta(memmap_dir)
    N = int(meta.get("total_frames", "0"))
    if N <= 0:
        raise RuntimeError("meta.txt missing total_frames or invalid")
    print(f"[meta] total_frames={N}  seq_len={args.seq_len}  stride={args.stride}  stamp={args.stamp_policy}")

    # build seq index
    seq_start_path, seq_rep_path, seq_vid_path = build_seq_index(
        memmap_dir, args.seq_len, args.stamp_policy, stride=args.stride, force=args.force_rebuild_seq_index
    )
    Ns = int(np.memmap(seq_start_path, dtype=np.uint64, mode="r").shape[0])
    print(f"[index] total_sequences={Ns}")
    print(f"[index] {seq_start_path.name}, {seq_vid_path.name}, {seq_rep_path.name}")

    pin = (device.type == "cuda")
    torch.backends.cudnn.benchmark = True

    # load model parts
    feat_net, head = load_checkpoint_into_parts(Path(args.model_ckpt), in_channels=args.C, device=device)
    feat_net.eval(); head.eval()

    # ---- pass 1: features ----
    feat_path = memmap_dir / f"frame_feat_C{args.C}_f16.dat"
    if (not feat_path.exists()) or args.force_rebuild_features:
        print(f"[feat] building features -> {feat_path.name}")
        # output memmap
        feat_mm = np.memmap(feat_path, dtype=np.float16, mode="w+", shape=(N, 256))

        ds_frame = FrameDatasetU8(memmap_dir/"frames.u8.dat", args.H, args.W, args.C, total_frames=N)
        use_workers = int(args.num_workers) if args.allow_workers else 0
        if (not args.allow_workers) and int(args.num_workers) > 0:
            print(f"[warn] Forcing num_workers=0 (was {args.num_workers}) to avoid Windows spawn/pickling MemoryError. Pass --allow_workers to override.")

        if use_workers > 0:
            dl_frame = DataLoader(ds_frame, batch_size=int(args.batch_size), shuffle=False,
                                  num_workers=use_workers, prefetch_factor=int(args.prefetch_factor),
                                  pin_memory=pin, persistent_workers=True)
        else:
            dl_frame = DataLoader(ds_frame, batch_size=int(args.batch_size), shuffle=False,
                                  num_workers=0, pin_memory=pin)

        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1,3,1,1)
        std  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1,3,1,1)
        mean1 = torch.tensor([float(args.mean)], device=device).view(1,1,1,1)
        std1  = torch.tensor([float(args.std)],  device=device).view(1,1,1,1)

        k = 0
        with torch.no_grad():
            for xb_u8 in tqdm(dl_frame, desc="CNN features"):
                xb_u8 = xb_u8.to(device, non_blocking=True)  # (B,C,H,W) uint8
                with torch.autocast(device_type="cuda", enabled=(device.type=="cuda")):
                    x = xb_u8.float().div(255.0)
                    if args.C == 1:
                        x = (x - mean1) / std1
                    else:
                        x = (x - mean) / std
                    f = feat_net(x)          # (B,256,1,1)
                    f = torch.flatten(f, 1)  # (B,256)
                fb = f.to(torch.float16).cpu().numpy()
                b = fb.shape[0]
                feat_mm[k:k+b, :] = fb
                k += b
        feat_mm.flush()
        print(f"[feat] done. wrote {k} frames")
    else:
        print(f"[feat] reusing cached features: {feat_path.name}")

    ds_seq = SeqFeatureDataset(feat_path, seq_start_path, N_frames=N, seq_len=args.seq_len)
    
    use_workers = int(args.num_workers) if args.allow_workers else 0
    
    if use_workers > 0:
        dl_seq = DataLoader(ds_seq, batch_size=int(args.batch_size), shuffle=False,
                            num_workers=use_workers, prefetch_factor=int(args.prefetch_factor),
                            pin_memory=pin, persistent_workers=True)
    else:
        dl_seq = DataLoader(ds_seq, batch_size=int(args.batch_size), shuffle=False,
                            num_workers=0, pin_memory=pin)

    seq_prob_path = out_dir / f"seq_prob_L{args.seq_len}_{args.stamp_policy}_s{args.stride}.f16.dat"
    seq_prob_mm = np.memmap(seq_prob_path, dtype=np.float16, mode="w+", shape=(len(ds_seq),))

    i0 = 0
    with torch.no_grad():
        for feats in tqdm(dl_seq, desc="LSTM head"):
            feats = feats.to(device, non_blocking=True)  # (B,L,256) f16
            logits = head(feats.to(torch.float32))
            prob = torch.sigmoid(logits)
            pb = prob.to(torch.float16).cpu().numpy()
            b = pb.shape[0]
            seq_prob_mm[i0:i0+b] = pb
            i0 += b
    seq_prob_mm.flush()
    print(f"[out] wrote {seq_prob_path} ({i0} seq probs)")

    if args.save_per_video_frame_scores:
        vout = out_dir / f"per_video_frame_scores_{args.kernel}_L{args.seq_len}_s{args.stride}"
        map_seq_prob_to_video_frames(memmap_dir, vout, seq_prob_path, seq_rep_path, seq_vid_path,
                                     stamp_policy=args.stamp_policy, seq_len=args.seq_len, kernel=args.kernel,
                                     frame_threshold=args.frame_threshold, hysteresis_low=args.hysteresis_low, dilate=args.dilate)
        print(f"[out] per-video frame scores in {vout}")

