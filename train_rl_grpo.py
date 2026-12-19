"""
Task 2: GRPO (Group Relative Policy Optimization) Fine-Tuning Pipeline
for Clinical-Safety Prescription OCR.

Intended to run on a free Kaggle/Colab T4 GPU (16 GB VRAM) after an initial
1-2 epoch SFT warmup on train_split.csv.
"""

from pathlib import Path
from typing import List, Tuple
import csv

import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

from rl_env import PrescriptionOcrEnv


def load_split(csv_path: Path, img_dir: Path) -> List[Tuple[str, str]]:
    with open(csv_path, "r", encoding="utf-8") as f:
        return [(str(img_dir / r["Images"]), r["Text"].strip()) for r in csv.DictReader(f)]


def compute_sequence_logprobs(
    model: VisionEncoderDecoderModel,
    pixel_values: torch.Tensor,
    sequences: torch.Tensor,
    pad_token_id: int,
) -> torch.Tensor:
    """Compute per-sequence log-probability sum over generated decoder tokens."""
    decoder_input_ids = sequences[:, :-1]
    target_ids = sequences[:, 1:]
    outputs = model(pixel_values=pixel_values, decoder_input_ids=decoder_input_ids)
    log_probs = torch.log_softmax(outputs.logits, dim=-1)
    token_lp = log_probs.gather(dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)
    mask = (target_ids != pad_token_id).float()
    return (token_lp * mask).sum(dim=-1)


def grpo_step(
    model: VisionEncoderDecoderModel,
    ref_model: VisionEncoderDecoderModel,
    processor: TrOCRProcessor,
    env: PrescriptionOcrEnv,
    sample_idx: int,
    group_size: int = 4,
    kl_beta: float = 0.04,
    device: str = "cuda",
) -> Tuple[torch.Tensor, float]:
    """
    Single GRPO update step:
      1. Sample G=4 candidate transcriptions with temperature sampling.
      2. Score each candidate in PrescriptionOcrEnv (asymmetric clinical reward).
      3. Normalize advantages within the group: A_i = (r_i - mean(r)) / (std(r) + 1e-6).
      4. Optimize clipped/REINFORCE policy objective with KL penalty to SFT reference.
    """
    obs = env.reset(sample_idx)
    img = Image.open(obs["image_path"]).convert("RGB")
    pixel_values = processor(images=img, return_tensors="pt").pixel_values.to(device)
    pv_group = pixel_values.repeat(group_size, 1, 1, 1)

    model.eval()
    with torch.no_grad():
        sequences = model.generate(
            pv_group,
            do_sample=True,
            temperature=0.8,
            top_p=0.95,
            max_new_tokens=32,
        )
        ref_lp = compute_sequence_logprobs(
            ref_model, pv_group, sequences, processor.tokenizer.pad_token_id
        )

    texts = processor.batch_decode(sequences, skip_special_tokens=True)
    rewards = torch.tensor(
        [env.step(txt)[0].reward for txt in texts],
        dtype=torch.float32,
        device=device,
    )
    advantages = (rewards - rewards.mean()) / (rewards.std() + 1e-6)

    model.train()
    policy_lp = compute_sequence_logprobs(
        model, pv_group, sequences, processor.tokenizer.pad_token_id
    )
    kl_div = (policy_lp - ref_lp).mean()
    loss = -(advantages.detach() * policy_lp).mean() + kl_beta * kl_div
    return loss, float(rewards.mean().item())
