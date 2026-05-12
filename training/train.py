from sklearn.metrics import accuracy_score
import gc
import os
import random
import csv
import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
from config_device import device

from datasets import datasetLoaders
from model import TemporalModel

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True

def train(args):
    
    seed_everything(args.seed)

    os.makedirs(args.save_dir, exist_ok=True)

    # TensorBoard

    writer = None

    if args.log_dir:
        try:
            os.makedirs(args.log_dir, exist_ok=True)
            writer = SummaryWriter(log_dir=args.log_dir)
        except Exception as e:
            print("[warn] TensorBoard unavailable:", e)

    # CSV metrics path
    metrics_csv = os.path.join(args.save_dir, "metrics.csv")
    write_header = not os.path.exists(metrics_csv) or os.path.getsize(metrics_csv) == 0

    def append_metrics_row(row_dict):
        fieldnames = ["epoch", "train_loss", "train_acc", "train_bal_acc",
                      "val_loss", "val_acc", "val_bal_acc",
                      "precision_pos", "recall_pos", "precision_neg", "recall_neg",
                      "f1", "auc"]
        with open(metrics_csv, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            if write_header and f.tell() == 0:
                w.writeheader()
            w.writerow({k: row_dict.get(k, "") for k in fieldnames})


    train_loader, val_loader = datasetLoaders(args)

    # ---- Model / Optim / Sched ----
    model = TemporalModel(
        sequence_length=args.seq_len,
        hidden_size=128,
        num_layers=2,
        freeze_cnn=args.freeze_cnn,
        in_channels=args.C
    ).to(device)

    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    total_optimizer_steps = max(1, (args.epochs * args.steps_per_epoch) // args.accum_steps)
    scaler = torch.amp.GradScaler(enabled=(device.type == "cuda") and (not args.no_amp))

    # GPU normalization (supports C=1 or C=3)
    if args.C == 1:
        mean = torch.tensor([0.5], device=device)[None, None, :, None, None]
        std  = torch.tensor([0.25], device=device)[None, None, :, None, None]
    else:
        # ImageNet
        mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, None, :, None, None]
        std  = torch.tensor([0.229, 0.224, 0.225], device=device)[None, None, :, None, None]

    if args.gpu_aug:
        try:
            import kornia.augmentation as K
            gpu_aug = nn.Sequential(
                K.RandomHorizontalFlip(p=0.5),
                K.RandomAffine(degrees=5.0, translate=(0.05, 0.05), p=0.8, align_corners=False),
                K.ColorJitter(brightness=0.1, contrast=0.1, p=0.8),
            ).to(device)
            use_kornia = True
        except Exception as e:
            print("[warn] Kornia not available, disable --gpu_aug or pip install kornia. Error:", e)
            use_kornia = False
    else:
        use_kornia = False

    best_val_accuracy = 0.0
    global_step = 0

    # Resume
    start_epoch = 0
    best_val = float("inf")
    epochs_no_improve = 0
    # ---- RESUME (safe with OneCycle) ----
    resume_sched_state = None  # loaded after scheduler is created

    resume_last_epoch_steps = 0 
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ckpt["model_state_dict"])
        if not args.resume_no_optim:
            optimizer.load_state_dict(ckpt.get("optimizer_state_dict", ckpt.get("optim", {})))
        else:
            print("[resume] Skipping optimizer state load (resume_no_optim).")

        start_epoch = ckpt.get("epoch", 0)
        final_val_loss = ckpt.get("loss", best_val)
        final_val_acc = ckpt.get("accuracy", best_val)
        final_val_pos_acc = ckpt.get("pos_accuracy", best_val)
        final_val_neg_acc = ckpt.get("neg_accuracy", best_val)

        if final_val_acc != float("inf") and args.last_val_acc:
            best_val_accuracy = final_val_acc 

        # compute how many *optimizer* steps have already happened
        eff_steps_per_epoch = max(1, args.steps_per_epoch // max(1, args.accum_steps))
        resume_last_epoch_steps = start_epoch * eff_steps_per_epoch

        if getattr(args, "scheduler", "onecycle").lower() == "onecycle":
            resume_sched_state = ckpt.get("scheduler_state_dict", None)
        else:
            resume_sched_state = None

        print(f"[resume] Loaded {args.resume} (epoch={start_epoch}, final_val_acc={final_val_acc:.4f})")
    else:
        start_epoch = 0
        resume_last_epoch_steps = 0

    eff_steps_per_epoch = max(1, args.steps_per_epoch // max(1, args.accum_steps))  # optimizer steps/epoch
    total_opt_steps = eff_steps_per_epoch * args.epochs

    scheduler = None
    if args.scheduler.lower() == "onecycle":
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=args.max_lr,
            total_steps=total_opt_steps,
            pct_start=args.pct_start,
            final_div_factor=args.final_div_factor,
            cycle_momentum=False,
            anneal_strategy="cos",
        )
    elif args.scheduler.lower() == "cosine":
        T0_steps = max(1, int(args.cosine_T0 * eff_steps_per_epoch))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=T0_steps, T_mult=args.cosine_Tmult, eta_min=args.cosine_eta_min
        )
    else:
        scheduler = None

	# ---- If resuming, load scheduler state AFTER scheduler exists ----
    if resume_sched_state is not None and scheduler is not None:
    	try:
        	scheduler.load_state_dict(resume_sched_state)
        	print("[resume] Loaded scheduler_state_dict")
    	except Exception as e:
        	print("[warn] couldn't load scheduler state:", e)
            
    # Training
    global_step = start_epoch * (args.steps_per_epoch // max(1, args.accum_steps))
    for epoch in range(start_epoch, args.epochs):
        model.train()
        running = 0.0
        n = 0

        train_loss = 0.0
        epoch_train_preds = []
        epoch_train_labels = []

        optimizer.zero_grad(set_to_none=True)

        # Gradient-accumulation bookkeeping (one "optimizer step" every accum_steps micro-batches)
        accumulated_logits = []
        accumulated_labels = []
        train_loss_sum = 0.0   # sample-weighted sum of raw BCE
        train_n = 0            # number of samples contributing to train_loss_sum
        # Running integrated metrics (updated only when we take a real optimizer step)
        current_epoch_acc = 0.0
        current_epoch_pos_acc = 0.0
        current_epoch_neg_acc = 0.0

        pbar = tqdm(train_loader, total=args.steps_per_epoch, desc=f"Train {epoch+1}/{args.epochs}")
        for step, (x_u8, y) in enumerate(pbar, start=1):
            x_u8 = x_u8.to(device, non_blocking=True)               # [B,L,C,H,W] uint8
            labels = y.to(device, dtype=torch.float32, non_blocking=True)
            sequences = x_u8.float().div_(255.0)
            if use_kornia:
                B, L, C, H, W = sequences.shape
                sequences = sequences.view(B*L, C, H, W)
                sequences = gpu_aug(sequences)
                sequences = sequences.view(B, L, C, H, W)
            sequences = (sequences - mean) / std

            with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda") and (not args.no_amp)):
                logits = model(sequences)
                loss_raw = loss_fn(logits, labels)
                if not torch.isfinite(loss_raw):
                    # Diagnostics: logits / labels stats
                    with torch.no_grad():
                        lg = logits.detach()
                        lg2 = torch.nan_to_num(lg, nan=0.0, posinf=0.0, neginf=0.0)
                        print("[fatal] non-finite loss_raw. logits stats:",
                            "min", float(lg2.min().item()),
                            "max", float(lg2.max().item()),
                            "mean", float(lg2.mean().item()),
                            "has_nan", bool(torch.isnan(lg).any().item()),
                            "has_inf", bool(torch.isinf(lg).any().item()))
                        print("[fatal] labels stats:",
                            "min", float(labels.min().item()),
                            "max", float(labels.max().item()),
                            "mean", float(labels.mean().item()))
                        print(f"[fatal] non-finite loss at epoch={epoch} step={step}. Aborting.")
                        return
                        
                loss = loss_raw / max(1, args.accum_steps)

            scaler.scale(loss).backward()

            if 'accumulated_logits' not in locals():
                accumulated_logits = []
                accumulated_labels = []
            accumulated_logits.append(logits.detach())
            accumulated_labels.append(labels.detach())

            took_step = False
            if step % args.accum_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                took_step = True
                global_step += 1
            if scheduler is not None and took_step and getattr(optimizer, "_step_count", 0) > 0:
                scheduler.step()
                
            # ---- Loss tracking (sample-weighted) ----
            bs = int(sequences.size(0))
            train_loss_sum += float(loss_raw.detach().item()) * bs
            train_n += bs

            if took_step:
                with torch.no_grad():
                    batch_logits = torch.cat(accumulated_logits, dim=0)
                    batch_labels = torch.cat(accumulated_labels, dim=0)

                    # Handle scalar corner cases
                    if batch_logits.dim() == 0:
                        batch_logits = batch_logits.unsqueeze(0)
                    if batch_labels.dim() == 0:
                        batch_labels = batch_labels.unsqueeze(0)

                    batch_probs = torch.sigmoid(batch_logits)
                    batch_preds = (batch_probs >= args.threshold).float()

                    epoch_train_labels.extend(batch_labels.cpu().numpy())
                    epoch_train_preds.extend(batch_preds.cpu().numpy())

                    cur_y = np.array(epoch_train_labels)
                    cur_p = np.array(epoch_train_preds)
                    current_epoch_acc = 100.0 * accuracy_score(cur_y, cur_p)
                    pos_mask = (cur_y == 1.0)
                    neg_mask = (cur_y == 0.0)
                    current_epoch_pos_acc = 100.0 * accuracy_score(cur_y[pos_mask], cur_p[pos_mask]) if pos_mask.sum() > 0 else 0.0
                    current_epoch_neg_acc = 100.0 * accuracy_score(cur_y[neg_mask], cur_p[neg_mask]) if neg_mask.sum() > 0 else 0.0

            if took_step:
                accumulated_logits.clear()
                accumulated_labels.clear()

            # ---- Progress bar ----
            pbar.set_postfix({
                'loss': f"{loss_raw.item():.4f}",
                'epoch_acc': f"{current_epoch_acc:.2f}%",
                'epoch_pos': f"{current_epoch_pos_acc:.2f}%",
                'epoch_neg': f"{current_epoch_neg_acc:.2f}%"
            })

            if step >= args.steps_per_epoch:
                break
            if step % 50 == 0:
                del x_u8, sequences, labels, logits, loss
                torch.cuda.empty_cache()
                gc.collect()

        # --- Calculate Final Training Epoch Metrics ---
        final_train_labels_np = np.array(epoch_train_labels)
        final_train_preds_np = np.array(epoch_train_preds)
        epoch_loss_avg = (train_loss_sum / max(1, train_n))  # sample-weighted avg raw BCE

        final_epoch_acc = 100. * accuracy_score(final_train_labels_np, final_train_preds_np)
        final_epoch_pos_mask = (final_train_labels_np == 1.0)
        final_epoch_neg_mask = (final_train_labels_np == 0.0)
        final_epoch_pos_acc = 100. * accuracy_score(final_train_labels_np[final_epoch_pos_mask], final_train_preds_np[final_epoch_pos_mask]) if final_epoch_pos_mask.sum() > 0 else 0
        final_epoch_neg_acc = 100. * accuracy_score(final_train_labels_np[final_epoch_neg_mask], final_train_preds_np[final_epoch_neg_mask]) if final_epoch_neg_mask.sum() > 0 else 0

        print(f"Train Loss: {epoch_loss_avg:.4f} | Acc: {final_epoch_acc:.2f}% | Pos Acc: {final_epoch_pos_acc:.2f}% | Neg Acc: {final_epoch_neg_acc:.2f}%")
        if writer is not None: writer.add_scalar('training/epoch_final_loss', epoch_loss_avg, epoch)
        if writer is not None: writer.add_scalar('training/epoch_final_accuracy', final_epoch_acc, epoch)
        if writer is not None: writer.add_scalar('training/epoch_final_pos_accuracy', final_epoch_pos_acc, epoch)
        if writer is not None: writer.add_scalar('training/epoch_final_neg_accuracy', final_epoch_neg_acc, epoch)

        # -------- Validation --------
        model.eval()
        val_loss_sum = 0.0
        val_n = 0
        epoch_val_preds = []
        epoch_val_labels = []

        with torch.no_grad(), torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda") and (not args.no_amp)):
            progress_bar_val = tqdm(val_loader, desc="Validation")
            for batch_idx, (x_u8, y) in enumerate(progress_bar_val):
                x_u8 = x_u8.to(device, non_blocking=True)
                labels = y.to(device, dtype=torch.float32, non_blocking=True)
                sequences = x_u8.float().div_(255.0)
                sequences = (sequences - mean) / std
                logits = model(sequences)
                loss = loss_fn(logits, labels)

                preds = (torch.sigmoid(logits.detach()) >= args.threshold).float()
                epoch_val_labels.extend(labels.cpu().numpy())
                epoch_val_preds.extend(preds.cpu().numpy())

                # Calculate integrated epoch metrics so far
                current_val_labels_np = np.array(epoch_val_labels)
                current_val_preds_np = np.array(epoch_val_preds)

                current_val_epoch_acc = 100. * accuracy_score(current_val_labels_np, current_val_preds_np)
                current_val_pos_mask = (current_val_labels_np == 1.0)
                current_val_neg_mask = (current_val_labels_np == 0.0)
                current_val_pos_acc = 100. * accuracy_score(current_val_labels_np[current_val_pos_mask], current_val_preds_np[current_val_pos_mask]) if current_val_pos_mask.sum() > 0 else 0
                current_val_neg_acc = 100. * accuracy_score(current_val_labels_np[current_val_neg_mask], current_val_preds_np[current_val_neg_mask]) if current_val_neg_mask.sum() > 0 else 0

                bs = int(sequences.size(0))
                val_loss_sum += float(loss.item()) * bs
                val_n += bs

                # Update progress bar
                progress_bar_val.set_postfix({
                    'avg_loss': f"{(val_loss_sum / max(1, val_n)):.4f}",
                    'epoch_acc': f"{current_val_epoch_acc:.2f}%",
                    'epoch_pos': f"{current_val_pos_acc:.2f}%",
                    'epoch_neg': f"{current_val_neg_acc:.2f}%"
                })

                # Log integrated validation metrics less frequently
                val_step = epoch * len(val_loader) + batch_idx  # Use a consistent step counter
                if batch_idx % 10 == 0:
                    if writer is not None: writer.add_scalar('validation/epoch_integrated_accuracy', current_val_epoch_acc, val_step)
                    if writer is not None: writer.add_scalar('validation/epoch_integrated_pos_accuracy', current_val_pos_acc, val_step)
                    if writer is not None: writer.add_scalar('validation/epoch_integrated_neg_accuracy', current_val_neg_acc, val_step)

                # Clear cache periodically
                if (batch_idx + 1) % 50 == 0:
                    del sequences, labels, logits, loss, preds
                    torch.cuda.empty_cache()
                    gc.collect()

        # --- Calculate Final Validation Epoch Metrics ---
        final_val_labels_np = np.array(epoch_val_labels)
        final_val_preds_np = np.array(epoch_val_preds)
        final_val_loss = val_loss_sum / max(1, val_n)

        final_val_acc = 100. * accuracy_score(final_val_labels_np, final_val_preds_np)
        final_val_pos_mask = (final_val_labels_np == 1.0)
        final_val_neg_mask = (final_val_labels_np == 0.0)
        final_val_pos_acc = 100. * accuracy_score(final_val_labels_np[final_val_pos_mask], final_val_preds_np[final_val_pos_mask]) if final_val_pos_mask.sum() > 0 else 0
        final_val_neg_acc = 100. * accuracy_score(final_val_labels_np[final_val_neg_mask], final_val_preds_np[final_val_neg_mask]) if final_val_neg_mask.sum() > 0 else 0

        print(f"Val Loss: {final_val_loss:.4f} | Acc: {final_val_acc:.2f}% | Pos Acc: {final_val_pos_acc:.2f}% | Neg Acc: {final_val_neg_acc:.2f}%")
        if writer is not None: writer.add_scalar('validation/epoch_final_loss', final_val_loss, epoch)
        if writer is not None: writer.add_scalar('validation/epoch_final_accuracy', final_val_acc, epoch)
        if writer is not None: writer.add_scalar('validation/epoch_final_pos_accuracy', final_val_pos_acc, epoch)
        if writer is not None: writer.add_scalar('validation/epoch_final_neg_accuracy', final_val_neg_acc, epoch)

        os.makedirs(os.path.join(args.save_dir, 'checkpoints'), exist_ok=True)
        checkpoint_path = os.path.join(args.save_dir, f'checkpoints/temporal_epoch_{epoch+1}.pth')
        # Also save in top-level directory with epoch number
        top_level_path = os.path.join(args.save_dir, f'temporal_lick_classifier_epoch_{epoch+1}.pth')

        model_save_dict = {
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': (scheduler.state_dict() if scheduler is not None else None),
            'loss': final_val_loss,
            'accuracy': final_val_acc,
            'pos_accuracy': final_val_pos_acc,
            'neg_accuracy': final_val_neg_acc,
        }

        # Save to both locations
        torch.save(model_save_dict, checkpoint_path)
        torch.save(model_save_dict, top_level_path)
        print(f"Model saved to {top_level_path} and {checkpoint_path}")

        # Save best model based on validation accuracy
        if final_val_acc > best_val_accuracy:
            best_val_accuracy = final_val_acc
            best_model_path = os.path.join(args.save_dir, 'temporal_lick_classifier_best.pth')
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': (scheduler.state_dict() if scheduler is not None else None),
                'loss': final_val_loss,
                'accuracy': final_val_acc,
            }, best_model_path)
            print(f"Saved best model to {best_model_path} (Val Acc: {final_val_acc:.2f}%)")

        torch.cuda.empty_cache()
        gc.collect()

    if writer is not None:
        writer.close()
    print(f"Training finished. Best validation accuracy: {best_val_accuracy:.2f}%")

