import json
from typing import Literal, Optional

import torch
from fire import Fire
from tqdm import tqdm
from transformers import AutoTokenizer

from src.generation_mixin_pf import LatentGenerationMixinPF, LatentGenerationConfigPF
from src.paths import MODELS
from src.models.gpt2 import COCONUTGPT2ForTokenClassification
from src.models.llama import COCONUTLlamaForTokenClassification


INVALID_ANSWER = float("inf")


def sanitize_token_ids(token_ids: torch.Tensor, vocab_size: int, fallback_id: int):
    out = token_ids.clone()
    bad = (out < 0) | (out >= vocab_size)
    if bad.any():
        out[bad] = fallback_id
    return out


def build_generator(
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

    class LatentGPT2LMHeadModel(MODELS[model_type]["class"], LatentGenerationMixinPF):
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
    return model, tokenizer, latent_id


def build_prm(
    prm_id: str,
    prm_model_family: Literal["gpt2", "llama"] = "gpt2",
    generator_tokenizer=None,
    model_dtype: Literal["bf16", "fp16", "fp32"] = "fp16",
):
    dtype = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": None,
    }[model_dtype]

    if prm_model_family == "llama":
        prm_tokenizer = AutoTokenizer.from_pretrained(prm_id)
        if prm_tokenizer.pad_token is None:
            prm_tokenizer.pad_token = prm_tokenizer.eos_token
        prm = COCONUTLlamaForTokenClassification.from_pretrained(
            prm_id,
            latent_id=prm_tokenizer.convert_tokens_to_ids("<|latent|>"),
            latent_start_id=prm_tokenizer.convert_tokens_to_ids("<|start-latent|>"),
            latent_end_id=prm_tokenizer.convert_tokens_to_ids("<|end-latent|>"),
            target_id=prm_tokenizer.convert_tokens_to_ids(">>"),
            pad_token_id=prm_tokenizer.pad_token_id,
            device_map="auto",
            torch_dtype=dtype,
        )
    else:
        prm_tokenizer = generator_tokenizer if generator_tokenizer is not None else AutoTokenizer.from_pretrained(prm_id)
        if prm_tokenizer.pad_token is None:
            prm_tokenizer.pad_token = prm_tokenizer.eos_token
        prm = COCONUTGPT2ForTokenClassification.from_pretrained(
            prm_id,
            latent_id=prm_tokenizer.convert_tokens_to_ids("<|latent|>"),
            latent_start_id=prm_tokenizer.convert_tokens_to_ids("<|start-latent|>"),
            latent_end_id=prm_tokenizer.convert_tokens_to_ids("<|end-latent|>"),
            target_id=prm_tokenizer.convert_tokens_to_ids(">>"),
            pad_token_id=prm_tokenizer.pad_token_id,
            device_map="auto",
            torch_dtype=dtype,
        )

    prm.eval()
    return prm, prm_tokenizer


def format_question(model_type: str, question: str) -> str:
    if model_type == "coconut":
        return question + "\n<|start-latent|>"
    return question + "<|start-latent|>"


def make_prm_scorer(prm, latent_id: int):
    @torch.no_grad()
    def scorer(input_ids: torch.Tensor, inputs_embeds: torch.Tensor, latent_id: int):
        vocab_size = prm.get_input_embeddings().weight.size(0)
        safe_ids = sanitize_token_ids(input_ids, vocab_size=vocab_size, fallback_id=latent_id).to(prm.device)
        attention_mask = torch.ones_like(safe_ids).to(prm.device)

        latent_mask = (safe_ids == latent_id)
        counts = latent_mask.sum(dim=1)
        if counts.max().item() == 0:
            return torch.zeros(safe_ids.size(0), device=input_ids.device)

        min_latents = counts[counts > 0].min().item()
        latent_embeds = []
        for b in range(safe_ids.size(0)):
            pos = latent_mask[b].nonzero(as_tuple=False).squeeze(-1)
            if pos.numel() == 0:
                latent_embeds.append(
                    torch.zeros(min_latents, inputs_embeds.size(-1), device=inputs_embeds.device, dtype=inputs_embeds.dtype)
                )
            else:
                latent_embeds.append(inputs_embeds[b, pos[:min_latents]])
        latent_embeds = torch.stack(latent_embeds, dim=0).to(prm.device)

        outputs = prm(
            input_ids=safe_ids,
            attention_mask=attention_mask,
            latent_embeds=latent_embeds,
            return_dict=True,
        )
        logits = outputs.logits.squeeze(-1)
        scores = torch.where(latent_mask.to(prm.device), logits, torch.zeros_like(logits)).sum(dim=-1)
        return scores.detach().to(input_ids.device)

    return scorer


@torch.no_grad()
def main(
    model_type: Literal["coconut", "codi"] = "coconut",
    data_path: str = "data/gsm_test.json",
    output_path: str = "pf_internal_outputs.jsonl",
    latent_length: int = 6,
    max_new_tokens: int = 256,
    sampling_by: Literal["dropout", "noise"] = "dropout",
    dropout_p: Optional[float] = 0.1,
    noise_std: Optional[float] = None,
    prm_id: str = "checkpoints/latentRM",
    prm_model_family: Literal["gpt2", "llama"] = "gpt2",
    pf_num_particles: int = 8,
    pf_branch_factor: int = 2,
    pf_resample_every: int = 2,
    pf_score_alpha: float = 1.0,
    pf_final_score_alpha: float = 1.0,
    model_dtype: Literal["bf16", "fp16", "fp32"] = "fp16",
):
    model, tokenizer, latent_id = build_generator(model_type=model_type, model_dtype=model_dtype)
    prm, _ = build_prm(
        prm_id=prm_id,
        prm_model_family=prm_model_family,
        generator_tokenizer=tokenizer,
        model_dtype=model_dtype,
    )

    prm_scorer = make_prm_scorer(prm, latent_id=latent_id)
    answer_extractor = MODELS[model_type]["answer_extractor"]
    data = json.load(open(data_path, "r", encoding="utf-8"))

    total = 0
    selected_correct = 0
    existence_correct = 0

    with open(output_path, "w", encoding="utf-8") as fout:
        for ex in tqdm(data):
            prompt = format_question(model_type, ex["question"])
            toks = tokenizer(prompt, return_tensors="pt").to(model.device)

            gen_cfg = LatentGenerationConfigPF(
                max_new_tokens=max_new_tokens,
                latent_length=latent_length,
                latent_do_sample=True,
                latent_do_sample_by=sampling_by,
                dropout_p=dropout_p,
                noise_std=noise_std,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                bos_token_id=tokenizer.bos_token_id,
                pf_enable=True,
                pf_num_particles=pf_num_particles,
                pf_branch_factor=pf_branch_factor,
                pf_resample_every=pf_resample_every,
                pf_score_alpha=pf_score_alpha,
                pf_final_score_alpha=pf_final_score_alpha,
                return_dict_in_generate=True,
                use_cache=False,
            )

            outputs = model.generate(
                **toks,
                generation_config=gen_cfg,
                process_reward_model=prm_scorer,
                return_dict_in_generate=True,
                use_cache=False,
            )

            seqs = outputs.sequences
            scores = outputs.particle_scores
            texts = tokenizer.batch_decode(seqs, skip_special_tokens=True)
            answers = [answer_extractor(t) for t in texts]

            best_idx = int(torch.argmax(scores).item())
            chosen_answer = answers[best_idx]
            gt = float(str(ex["answer"]).replace(",", ""))
            any_correct = any(a == gt for a in answers)
            chosen_correct = chosen_answer == gt

            total += 1
            existence_correct += int(any_correct)
            selected_correct += int(chosen_correct)

            row = {
                "question": ex["question"],
                "gt_answer": gt,
                "chosen_answer": chosen_answer,
                "chosen_correct": chosen_correct,
                "exists_correct_particle": any_correct,
                "aggregation_gap_case": bool(any_correct and not chosen_correct),
                "particles": [
                    {"score": float(scores[i].item()), "answer": answers[i], "text": texts[i]}
                    for i in range(len(texts))
                ],
            }
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Selection Accuracy: {selected_correct / total * 100:.2f}%")
    print(f"Candidate Existence Rate: {existence_correct / total * 100:.2f}%")
    print(f"Aggregation Gap: {(existence_correct - selected_correct) / total * 100:.2f}%")


if __name__ == "__main__":
    Fire(main)