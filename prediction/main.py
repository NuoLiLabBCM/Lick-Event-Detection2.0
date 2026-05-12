import argparse

from prediction import prediction

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--memmap_dir", type=str, required=True)
    ap.add_argument("--model_ckpt", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--H", type=int, default=224)
    ap.add_argument("--W", type=int, default=224)
    ap.add_argument("--C", type=int, default=1)
    ap.add_argument("--mean", type=float, default=0.5, help="Grayscale normalization mean (after /255). Must match training.")
    ap.add_argument("--std", type=float, default=0.25, help="Grayscale normalization std (after /255). Must match training.")
    ap.add_argument("--seq_len", type=int, default=21)
    ap.add_argument("--stamp_policy", type=str, default="end", choices=["end","center"])
    ap.add_argument("--stride", type=int, default=1, help="stride for building seq index (reduces #windows)")
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--allow_workers", action="store_true", help="Allow DataLoader workers (Windows may crash with MemoryError). Default forces num_workers=0 for safety.")
    ap.add_argument("--prefetch_factor", type=int, default=2)
    ap.add_argument("--force_rebuild_seq_index", action="store_true")
    ap.add_argument("--force_rebuild_features", action="store_true")
    ap.add_argument("--save_per_video_frame_scores", action="store_true")
    ap.add_argument("--kernel", type=str, default="delta_end", choices=["delta_end","tri_end","exp_end"])
    ap.add_argument("--frame_threshold", type=float, default=0.5,
                    help="Threshold for writing optional binary per-frame predictions (u8).")
    ap.add_argument("--hysteresis_low", type=float, default=-1.0,
                    help="If >=0 and <frame_threshold, use hysteresis (enter at high, exit below low).")
    ap.add_argument("--dilate", type=int, default=0,
                    help="Binary dilation radius (frames) applied after thresholding.")

    args = ap.parse_args()

    prediction(args)

if __name__ == "__main__":
    main()