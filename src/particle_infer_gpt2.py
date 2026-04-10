# src/particle_infer_gpt2.py
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from typing import Literal, Optional

import torch
from fire import Fire
from tqdm import tqdm
from transformers import AutoTokenizer

from src.generation_mixin import LatentGenerationMixin, LatentGenerationConfig
from src.paths import MODELS


@dataclass
class Particle:
    text: str
    parsed_answer: float
    score: float
    support: int
    latent_norm: Optional[float] = None


def build_model(
    model_type: Literal["coconut", "codi"] = "coconut",
    model_dtype: Literal["bf16", "fp16", "fp32"] = "fp16",
):
    model_id = MODELS[model_type]["id"]

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    latent_id = tokenizer.convert_tokens_to_ids("<|latent|>")
    start_id = tokenizer.convert_tokens_to_ids("<|start-latent|>")
    end_id = tokenizer.convert_tokens_to_ids("<|end-latent|>")

    class LatentGPT2LMHeadModel(MODELS[model_type]["class"], LatentGenerationMixin):
        def __init__(self, config):
            super().__init__(config)

    dtype = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": None,
    }[model_dtype]

    model = LatentGPT2LMHeadModel.from_pretrained(
        model_id,
        latent_id=latent_id,
        latent_start_id=start_id,
        latent_end_id=end_id,
        attn_pdrop=0.0,
        embd_pdrop=0.0,
        pad_token_id=tokenizer.pad_token_id,
        device_map="auto",
        torch_dtype=dtype,
    )
    model.eval()
    return model, tokenizer


def format_question(model_type: str, question: str) -> str:
    if model_type == "coconut":
        return question + "\n<|start-latent|>"
    return question + "<|start-latent|>"


@torch.no_grad()
def propose_particles(
    model,
    tokenizer,
    model_type: str,
    question: str,
    k: int = 8,
    latent_length: int = 6,
    max_new_tokens: int = 256,
    sampling_by: Literal["dropout", "noise"] = "dropout",
    dropout_p: Optional[float] = 0.1,
    noise_std: Optional[float] = None,
):
    prompt = format_question(model_type, question)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    gen_cfg = LatentGenerationConfig(
        max_new_tokens=max_new_tokens,
        latent_length=latent_length,
        latent_do_sample=(k > 1),
        latent_do_sample_by=sampling_by if k > 1 else None,
        dropout_p=dropout_p,
        noise_std=noise_std,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        bos_token_id=tokenizer.bos_token_id,
    )

    outputs = model.generate(
        **inputs,
        generation_config=gen_cfg,
        num_return_sequences=k,
        return_dict_in_generate=True,
        use_cache=True,
    )

    texts = tokenizer.batch_decode(outputs.sequences, skip_special_tokens=True)
    answers = [MODELS[model_type]["answer_extractor"](t) for t in texts]

    counts = Counter(answers)
    particles = []

    latent_thoughts = getattr(outputs, "latent_thoughts", None)
    for i, (text, ans) in enumerate(zip(texts, answers)):
        support = counts[ans]
        score = support / k  # 第一版：只用一致性当权重

        latent_norm = None
        if latent_thoughts is not None:
            if isinstance(latent_thoughts, torch.Tensor):
                latent_norm = float(latent_thoughts[i].norm(dim=-1).mean().item())

        particles.append(
            Particle(
                text=text,
                parsed_answer=ans,
                score=score,
                support=support,
                latent_norm=latent_norm,
            )
        )

    return particles


def aggregate_particles(particles, mode: Literal["top1", "vote", "best_score"] = "vote"):
    if mode == "top1":
        return particles[0]

    if mode == "best_score":
        return sorted(
            particles,
            key=lambda x: (x.score, x.support, x.parsed_answer != float("inf")),
            reverse=True,
        )[0]

    # 默认：按答案做 weighted vote
    ans2score = defaultdict(float)
    ans2particle = {}
    for p in particles:
        ans2score[p.parsed_answer] += p.score
        if p.parsed_answer not in ans2particle or p.score > ans2particle[p.parsed_answer].score:
            ans2particle[p.parsed_answer] = p

    best_answer = sorted(ans2score.items(), key=lambda x: x[1], reverse=True)[0][0]
    return ans2particle[best_answer]


def main(
    model_type: Literal["coconut", "codi"] = "coconut",
    data_path: str = "data/gsm_test.json",
    output_path: str = "particle_outputs.jsonl",
    k: int = 8,
    latent_length: int = 6,
    max_new_tokens: int = 256,
    sampling_by: Literal["dropout", "noise"] = "dropout",
    dropout_p: Optional[float] = 0.1,
    noise_std: Optional[float] = None,
    aggregate_mode: Literal["top1", "vote", "best_score"] = "vote",
    model_dtype: Literal["bf16", "fp16", "fp32"] = "fp16",
):
    model, tokenizer = build_model(model_type=model_type, model_dtype=model_dtype)

    data = json.load(open(data_path, "r", encoding="utf-8"))

    total = 0
    selected_correct = 0
    existence_correct = 0

    with open(output_path, "w", encoding="utf-8") as fout:
        for ex in tqdm(data):
            gt = float(str(ex["answer"]).replace(",", ""))
            particles = propose_particles(
                model=model,
                tokenizer=tokenizer,
                model_type=model_type,
                question=ex["question"],
                k=k,
                latent_length=latent_length,
                max_new_tokens=max_new_tokens,
                sampling_by=sampling_by,
                dropout_p=dropout_p,
                noise_std=noise_std,
            )

            chosen = aggregate_particles(particles, mode=aggregate_mode)

            any_correct = any(p.parsed_answer == gt for p in particles)
            chosen_correct = chosen.parsed_answer == gt

            total += 1
            existence_correct += int(any_correct)
            selected_correct += int(chosen_correct)

            row = {
                "question": ex["question"],
                "gt_answer": gt,
                "chosen_answer": chosen.parsed_answer,
                "chosen_correct": chosen_correct,
                "exists_correct_particle": any_correct,
                "aggregation_gap_case": bool(any_correct and not chosen_correct),
                "particles": [asdict(p) for p in particles],
            }
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Selection Accuracy: {selected_correct / total * 100:.2f}%")
    print(f"Candidate Existence Rate: {existence_correct / total * 100:.2f}%")
    print(
        f"Aggregation Gap: {(existence_correct - selected_correct) / total * 100:.2f}%"
    )


if __name__ == "__main__":
    Fire(main)