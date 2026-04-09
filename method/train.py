#!/usr/bin/env python3
"""
Training script for In-Context Counterfactual Reasoning.

Trains a Transformer on synthetic counterfactual regression data:
- SCM: Y = β·X + U_Y
- Sequence: (x₁,y₁),...,(xₙ,yₙ), z, x^CF, y^CF
- Loss: MSE(ŷ^CF, y^CF)

Reference: Miller et al. 2025, "Counterfactual reasoning: an analysis of in-context emergence"
"""

import os
import sys
sys.path.insert(0, "/home/user")

import json
import time
import argparse
import random
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from method.dataset import CounterfactualDataGenerator, effective_support_size
from method.model import build_model


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _is_gpu_node() -> bool:
    """Check if we're on a GPU node by looking for GPU device files."""
    import os
    return os.path.exists("/dev/nvidia0") or os.path.exists("/dev/nvidia-uvm")


def parse_args():
    parser = argparse.ArgumentParser(description="Train counterfactual regression model")
    # Model
    parser.add_argument("--n_dims", type=int, default=5)
    parser.add_argument("--n_positions", type=int, default=50)
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--n_layer", type=int, default=6)
    parser.add_argument("--n_head", type=int, default=4)
    parser.add_argument("--variant", type=str, default="standard",
                        choices=["standard", "ao", "mlp"])
    # Data
    parser.add_argument("--theta_dist", type=str, default="uniform",
                        choices=["uniform", "normal"])
    parser.add_argument("--transformation", type=str, default="addlin",
                        choices=["addlin", "mul", "tanh", "sigmoid"])
    parser.add_argument("--constant_z", type=int, default=14,  # z=14 as in paper's fixed-z experiments
                        help="Use fixed z index (1-indexed), or -1 for random")
    # Training
    parser.add_argument("--train_steps", type=int, default=50000)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_steps", type=int, default=500)
    parser.add_argument("--resume_from", type=str, default=None,
                        help="Resume from checkpoint (.pt file)")
    # Logging
    parser.add_argument("--eval_every", type=int, default=1000)
    parser.add_argument("--save_every", type=int, default=10000)
    parser.add_argument("--log_every", type=int, default=100)
    # Output
    parser.add_argument("--output_dir", type=str, default="/home/user/checkpoints")
    parser.add_argument("--exp_name", type=str, default=None)
    # Misc
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--n_eval_samples", type=int, default=6400,
                        help="Number of samples for evaluation")
    return parser.parse_args()


def get_learning_rate(step: int, warmup_steps: int, lr: float):
    if step < warmup_steps:
        return lr * step / warmup_steps
    return lr


def evaluate(model, data_generator, n_samples: int, batch_size: int, device: str):
    """Evaluate model on a test set."""
    model.eval()
    all_losses = []
    n_eval_batches = (n_samples + batch_size - 1) // batch_size

    with torch.no_grad():
        for _ in range(n_eval_batches):
            n_points = random.randint(2, 50)
            data_gen_eval = CounterfactualDataGenerator(
                embedding_dim=data_generator.E,
                batch_size=batch_size,
                seed=None,
                theta_dist=data_generator.theta_dist,
                transformation=data_generator.transformation,
            )
            seq, target, z_indices = data_gen_eval.sample_sequence(
                n_points=n_points,
                block_setup=True,
                constant_z=data_generator.constant_z if data_generator.constant_z else None,
            )
            seq = seq.to(device)
            target = target.to(device)

            pred, loss = model(seq)
            all_losses.append(loss.item())

    avg_loss = np.mean(all_losses)
    std_loss = np.std(all_losses)
    return avg_loss, std_loss


def main():
    args = parse_args()
    set_seed(args.seed)

    # Device — always prefer cuda if available, but also accept --device override
    # Force cuda when torch.cuda.is_available() is False but we're on a GPU node
    # (can happen when container env vars are stripped by --containall --cleanenv)
    if args.device:
        device = args.device
    else:
        device = "cuda" if (torch.cuda.is_available() or _is_gpu_node()) else "cpu"


def _is_gpu_node() -> bool:
    """Check if we're on a GPU node by looking for GPU device files."""
    import os
    return os.path.exists("/dev/nvidia0") or os.path.exists("/dev/nvidia-uvm")

    # Output directory
    exp_name = args.exp_name or f"cf_{args.variant}_l{args.n_layer}_h{args.n_head}_d{args.d_model}_{args.theta_dist}_z{args.constant_z}"
    output_dir = os.path.join(args.output_dir, exp_name)
    os.makedirs(output_dir, exist_ok=True)

    print(f"[{datetime.now()}] Starting experiment: {exp_name}")
    print(f"Device: {device}")
    print(f"Config: {vars(args)}")

    # Save config
    with open(os.path.join(output_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    # Data generator
    z_for_gen = args.constant_z if args.constant_z > 0 else None
    data_gen = CounterfactualDataGenerator(
        embedding_dim=args.n_dims,
        batch_size=args.batch_size,
        seed=args.seed,
        theta_dist=args.theta_dist,
        transformation=args.transformation,
    )
    data_gen.constant_z = z_for_gen

    # Model
    model = build_model(
        n_dims=args.n_dims,
        n_positions=args.n_positions,
        n_vars=2,
        d_model=args.d_model,
        n_layer=args.n_layer,
        n_head=args.n_head,
        block_setup=True,
        variant=args.variant,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    # Logging
    train_history = []
    eval_history = []

    # Resume from checkpoint if provided
    start_step = 0
    if args.resume_from:
        ckpt_path = args.resume_from
        if os.path.exists(ckpt_path):
            print(f"[{datetime.now()}] Resuming from checkpoint: {ckpt_path}")
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            start_step = ckpt.get("step", 0)
            print(f"  Resumed from step {start_step}")
            # Adjust learning rate for resumed optimizer state
            for param_group in optimizer.param_groups:
                param_group["lr"] = args.learning_rate
        else:
            print(f"WARNING: Resume checkpoint not found: {ckpt_path}")

    # Initial evaluation
    if start_step == 0:
        print(f"[{datetime.now()}] Initial evaluation...")
        init_loss, init_std = evaluate(model, data_gen, args.n_eval_samples, args.batch_size, device)
        print(f"  Initial MSE: {init_loss:.6f} ± {init_std:.6f}")
        print(f"  Initial log MSE: {np.log(init_loss + 1e-10):.4f}")
        eval_history.append({"step": 0, "mse": init_loss, "mse_std": init_std, "log_mse": np.log(init_loss + 1e-10)})
    else:
        print(f"[{datetime.now()}] Skipping initial eval (resuming)...")

    step = start_step
    start_time = time.time()

    # Training loop with curriculum on n_points
    for step in range(start_step, args.train_steps):
        model.train()

        # Curriculum: gradually increase number of in-context examples
        # Paper uses: start=2, end=50, inc=2, interval=2000
        # For simplicity, use random between 2 and 50
        n_points = random.randint(2, min(50, max(2, step // 1000 + 2)))

        # Sample batch
        seq, target, z_indices = data_gen.sample_sequence(
            n_points=n_points,
            block_setup=True,
        )
        seq = seq.to(device)
        target = target.to(device)

        # Forward pass
        optimizer.zero_grad()
        _, loss = model(seq)

        # Backward
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        # Log
        if (step + 1) % args.log_every == 0:
            lr = get_learning_rate(step + 1, args.warmup_steps, args.learning_rate)
            elapsed = time.time() - start_time
            print(f"[{datetime.now()}] Step {step+1}/{args.train_steps} | "
                  f"MSE: {loss.item():.6f} | "
                  f"log MSE: {np.log(loss.item() + 1e-10):.4f} | "
                  f"n_points: {n_points} | "
                  f"LR: {lr:.6f} | "
                  f"Elapsed: {elapsed:.1f}s")

            train_history.append({
                "step": step + 1,
                "mse": loss.item(),
                "n_points": n_points,
                "lr": lr,
            })

        # Evaluate
        if (step + 1) % args.eval_every == 0:
            eval_loss, eval_std = evaluate(model, data_gen, args.n_eval_samples, args.batch_size, device)
            print(f"  >>> EVAL Step {step+1}: MSE={eval_loss:.6f} ± {eval_std:.6f}, log MSE={np.log(eval_loss + 1e-10):.4f}")
            eval_history.append({
                "step": step + 1,
                "mse": eval_loss,
                "mse_std": eval_std,
                "log_mse": np.log(eval_loss + 1e-10),
            })

        # Save checkpoint at multiples of save_every (after start_step)
        completed = step - start_step + 1
        if completed % args.save_every == 0:
            ckpt_path = os.path.join(output_dir, f"model_step{step+1}.pt")
            torch.save({
                "step": step + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "config": vars(args),
            }, ckpt_path)
            print(f"  Saved checkpoint: {ckpt_path}")

    # Final save
    final_path = os.path.join(output_dir, "model_final.pt")
    torch.save({
        "step": args.train_steps,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": vars(args),
    }, final_path)
    print(f"Saved final model: {final_path}")

    # Save history
    with open(os.path.join(output_dir, "train_history.json"), "w") as f:
        json.dump(train_history, f, indent=2)
    with open(os.path.join(output_dir, "eval_history.json"), "w") as f:
        json.dump(eval_history, f, indent=2)

    # Final evaluation
    final_loss, final_std = evaluate(model, data_gen, args.n_eval_samples, args.batch_size, device)
    print(f"\nFinal Results:")
    print(f"  MSE: {final_loss:.6f} ± {final_std:.6f}")
    print(f"  log MSE: {np.log(final_loss + 1e-10):.4f}")
    print(f"  Training time: {time.time() - start_time:.1f}s")


if __name__ == "__main__":
    main()
