import argparse
import matplotlib
matplotlib.use("Agg")
from train import train


# ---------------- Main ----------------


def main():
    ap = argparse.ArgumentParser()
    # Paths
    ap.add_argument("--train_frames", type=str, required=True)
    ap.add_argument("--train_starts", type=str, required=True)
    ap.add_argument("--train_labels", type=str, required=True)
    ap.add_argument("--val_frames", type=str, required=True)
    ap.add_argument("--val_starts", type=str, required=True)
    ap.add_argument("--val_labels", type=str, required=True)
    # Shapes
    ap.add_argument("--H", type=int, default=224)
    ap.add_argument("--W", type=int, default=224)
    ap.add_argument("--C", type=int, default=3)
    ap.add_argument("--seq_len", type=int, default=15)
    # Train hyperparams
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--accum_steps", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--steps_per_epoch", type=int, default=20000)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--prefetch_factor", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max_lr", type=float, default=3e-3)
    ap.add_argument("--pct_start", type=float, default=0.3)
    ap.add_argument("--final_div_factor", type=float, default=25.0)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--pos_fraction", type=float, default=0.5)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--val_subset", type=int, default=100000)
    ap.add_argument("--freeze_cnn", action="store_true")
    ap.add_argument("--gpu_aug", action="store_true")
    ap.add_argument("--last_val_acc", action="store_true")
    # Scheduler toggle
    ap.add_argument("--scheduler", type=str, default="onecycle", choices=["onecycle", "cosine", "none"])

    ap.add_argument("--cosine_T0", type=int, default=10)
    ap.add_argument("--cosine_Tmult", type=int, default=2)
    ap.add_argument("--cosine_eta_min", type=float, default=1e-6)
    # Early stopping
    ap.add_argument("--early_stop_patience", type=int, default=8)
    # Logging / Saving
    ap.add_argument("--save_dir", type=str, default="./ckpts")
    ap.add_argument("--log_dir", type=str, default=None)
    ap.add_argument("--resume", type=str, default=None)
    ap.add_argument("--resume_no_optim", action="store_true",
                    help="When resuming, do NOT load optimizer state (recommended if changing scheduler/LR).")
    ap.add_argument("--no_amp", action="store_true", help="Disable AMP/GradScaler (more stable, slower).")
    ap.add_argument("--lstm_fp32", action="store_true", default=True,
                    help="Run LSTM+FC head in float32 even when autocast is enabled (recommended for stability).")
    ap.add_argument("--seed", type=int, default=42)
    # Metrics/AUC control
    ap.add_argument("--max_auc_samples", type=int, default=200000)
    args = ap.parse_args()

    train(args)


if __name__ == "__main__":
    import multiprocessing as mp
    mp.freeze_support()
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    main()
