import json
import math
from dataclasses import dataclass, field, asdict
from typing import Literal, Optional, List, Any

import torch
from fire import Fire
from tqdm import tqdm
from transformers import AutoTokenizer

from src.generation_mixin import LatentGenerationMixin, LatentGenerationConfig
from src.paths import MODELS
from src.models.gpt2 import COCONUTGPT2ForTokenClassification
from src.models.llama import COCONUTLlamaForTokenClassification


INVALID_ANSWER = float("inf")
def sanitize_token_ids(token_ids: torch.Tensor, vocab_size: int, fallback_id: int):
    """
    把越界 token id 替换成 fallback_id，避免 embedding/index_select 触发 CUDA assert
    """
    out = token_ids.clone()
    bad_mask = (out < 0) | (out >= vocab_size)
    if bad_mask.any():
        out[bad_mask] = fallback_id
    return out, bad_mask

@dataclass
class ParticleState:
    input_ids: torch.Tensor              # [seq_len], cpu
    inputs_embeds: torch.Tensor          # [seq_len, hidden], cpu
    cum_score: float = 0.0
    round_scores: List[float] = field(default_factory=list)
    final_score: Optional[float] = None
    final_text: Optional[str] = None
    final_answer: Optional[float] = None


def parse_int_list(x: Any) -> List[int]:
    if isinstance(x, int):
        return [x]
    if isinstance(x, str):
        return [int(v.strip()) for v in x.split(",") if v.strip()]
    if isinstance(x, (list, tuple)):
        out = []
        for item in x:
            if isinstance(item, int):
                out.append(item)
            elif isinstance(item, str):
                out.extend(int(v.strip()) for v in item.split(",") if v.strip())
            else:
                out.append(int(item))
        return out
    return [int(x)]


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


def get_input_embedding_layer(model):
    if hasattr(model, "transformer") and hasattr(model.transformer, "wte"):
        return model.transformer.wte
    return model.get_input_embeddings()


@torch.no_grad()
def initial_particle(model, tokenizer, model_type: str, question: str) -> ParticleState:
    prompt = format_question(model_type, question)
    toks = tokenizer(prompt, return_tensors="pt")
    input_ids = toks["input_ids"].to(model.device)
    emb_layer = get_input_embedding_layer(model)
    inputs_embeds = emb_layer(input_ids)
    return ParticleState(
        input_ids=input_ids[0].detach().cpu(),
        inputs_embeds=inputs_embeds[0].detach().cpu(),
        cum_score=0.0,
        round_scores=[],
    )


def extract_all_latent_embeds(full_ids: torch.Tensor, full_embeds: torch.Tensor, latent_id: int) -> torch.Tensor:
    # full_ids: [seq_len], full_embeds: [seq_len, hidden]
    pos = (full_ids == latent_id).nonzero(as_tuple=False).squeeze(-1)
    if pos.numel() == 0:
        return full_embeds.new_zeros((0, full_embeds.size(-1)))
    return full_embeds[pos]


@torch.no_grad()
def score_particle_with_prm(
    prm,
    prm_model_family: str,
    prm_tokenizer,
    tokenizer,
    full_ids: torch.Tensor,        # [seq_len]
    full_embeds: torch.Tensor,     # [seq_len, hidden]
    latent_id: int,
) -> float:
    latent_embeds = extract_all_latent_embeds(full_ids, full_embeds, latent_id)  # [n_latent, hidden]

    if latent_embeds.numel() == 0:
        return 0.0

    vocab_size = prm.get_input_embeddings().weight.size(0)
    safe_ids, _ = sanitize_token_ids(full_ids, vocab_size=vocab_size, fallback_id=latent_id)

    input_ids = safe_ids.unsqueeze(0).to(prm.device)
    attention_mask = torch.ones_like(input_ids).to(prm.device)
    latent_embeds = latent_embeds.unsqueeze(0).to(prm.device)

    outputs = prm(
        input_ids=input_ids,
        attention_mask=attention_mask,
        latent_embeds=latent_embeds,
        return_dict=True,
    )
    logits = outputs.logits.squeeze(-1)  # [1, seq_len]
    mask = (input_ids == latent_id)
    score = torch.where(mask, logits, torch.zeros_like(logits)).sum(dim=-1)[0].item()
    return float(score)
@torch.no_grad()
def generate_children(
    model,
    tokenizer,
    prm,
    prm_model_family: str,
    prm_tokenizer,
    particle: ParticleState,
    latent_id: int,
    branch_factor: int,
    round_latent_steps: int,
    round_text_tokens: int,
    sampling_by: Literal["dropout", "noise"] = "dropout",
    dropout_p: Optional[float] = 0.1,
    noise_std: Optional[float] = None,
):
    input_ids = particle.input_ids.unsqueeze(0).to(model.device)
    inputs_embeds = particle.inputs_embeds.unsqueeze(0).to(model.device)
    attention_mask = torch.ones(input_ids.shape, dtype=torch.long, device=model.device)

    gen_cfg = LatentGenerationConfig(
        max_new_tokens=round_text_tokens,
        latent_length=round_latent_steps,
        latent_do_sample=True,
        latent_do_sample_by=sampling_by,
        dropout_p=dropout_p,
        noise_std=noise_std,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        bos_token_id=tokenizer.bos_token_id,
    )

    outputs = model.generate(
        input_ids=input_ids,
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        generation_config=gen_cfg,
        num_return_sequences=branch_factor,
        return_dict_in_generate=True,
        use_cache=True,
    )

    seqs = outputs.sequences.detach()              # [B, new_len]
    latent_thoughts = getattr(outputs, "latent_thoughts", None)
    parent_len = particle.input_ids.size(0)
    emb_layer = get_input_embedding_layer(model)

    children = []
    for i in range(seqs.size(0)):
        full_ids = seqs[i]  # [new_len]

        # prefix embeds 保持为 parent 的真实 embeds
        prefix_embeds = particle.inputs_embeds.to(model.device)  # [parent_len, hidden]

        # 新增部分的 token ids
        if full_ids.size(0) > parent_len:
            new_ids_raw = full_ids[parent_len:].to(model.device)  # [delta]
            vocab_size = emb_layer.weight.size(0)

            # 先清洗越界 id，避免 emb lookup 直接炸
            new_ids_safe, _ = sanitize_token_ids(
                new_ids_raw,
                vocab_size=vocab_size,
                fallback_id=latent_id,
            )

            new_embeds = emb_layer(new_ids_safe.unsqueeze(0))[0]  # [delta, hidden]

            # 只替换“本轮新增”的 latent token 为当前 latent_thoughts
            if latent_thoughts is not None:
                new_latent_pos = (new_ids_safe == latent_id).nonzero(as_tuple=False).squeeze(-1)
                if new_latent_pos.numel() > 0:
                    use_n = min(new_latent_pos.numel(), latent_thoughts[i].size(0))
                    new_embeds[new_latent_pos[:use_n]] = latent_thoughts[i][:use_n]

            full_embeds = torch.cat([prefix_embeds, new_embeds], dim=0)
        else:
            full_embeds = prefix_embeds

        rm_score = score_particle_with_prm(
            prm=prm,
            prm_model_family=prm_model_family,
            prm_tokenizer=prm_tokenizer,
            tokenizer=tokenizer,
            full_ids=full_ids,
            full_embeds=full_embeds,
            latent_id=latent_id,
        )

        child = ParticleState(
            input_ids=full_ids.detach().cpu(),
            inputs_embeds=full_embeds.detach().cpu(),
            cum_score=particle.cum_score + rm_score,
            round_scores=particle.round_scores + [rm_score],
        )
        children.append(child)

    return children


def resample_particles(
    particles: List[ParticleState],
    num_particles: int,
    mode: Literal["topk"] = "topk",
) -> List[ParticleState]:
    if mode == "topk":
        particles = sorted(particles, key=lambda x: x.cum_score, reverse=True)
        return particles[:num_particles]
    raise ValueError(f"Unsupported resample mode: {mode}")


@torch.no_grad()
def final_decode_and_score(
    model,
    tokenizer,
    prm,
    prm_model_family: str,
    prm_tokenizer,
    particle: ParticleState,
    latent_id: int,
    final_latent_steps: int,
    final_max_new_tokens: int,
    use_final_rm: bool = True,
    final_score_alpha: float = 1.0,
):
    input_ids = particle.input_ids.unsqueeze(0).to(model.device)
    inputs_embeds = particle.inputs_embeds.unsqueeze(0).to(model.device)
    attention_mask = torch.ones(input_ids.shape, dtype=torch.long, device=model.device)

    gen_cfg = LatentGenerationConfig(
        max_new_tokens=final_max_new_tokens,
        latent_length=final_latent_steps,
        latent_do_sample=False,
        latent_do_sample_by=None,
        dropout_p=None,
        noise_std=None,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        bos_token_id=tokenizer.bos_token_id,
    )

    outputs = model.generate(
        input_ids=input_ids,
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        generation_config=gen_cfg,
        num_return_sequences=1,
        return_dict_in_generate=True,
        use_cache=True,
    )

    seq = outputs.sequences[0].detach()
    latent_thoughts = getattr(outputs, "latent_thoughts", None)
    parent_len = particle.input_ids.size(0)
    emb_layer = get_input_embedding_layer(model)

    prefix_embeds = particle.inputs_embeds.to(model.device)
    if seq.size(0) > parent_len:
        new_ids_raw = seq[parent_len:].to(model.device)
        vocab_size = emb_layer.weight.size(0)

        new_ids_safe, _ = sanitize_token_ids(
            new_ids_raw,
            vocab_size=vocab_size,
            fallback_id=latent_id,
        )

        new_embeds = emb_layer(new_ids_safe.unsqueeze(0))[0]

        if latent_thoughts is not None:
            new_latent_pos = (new_ids_safe == latent_id).nonzero(as_tuple=False).squeeze(-1)
            if new_latent_pos.numel() > 0:
                use_n = min(new_latent_pos.numel(), latent_thoughts[0].size(0))
                new_embeds[new_latent_pos[:use_n]] = latent_thoughts[0][:use_n]
        full_embeds = torch.cat([prefix_embeds, new_embeds], dim=0)
    else:
        full_embeds = prefix_embeds

    text = tokenizer.batch_decode(seq.unsqueeze(0), skip_special_tokens=True)[0]
    answer = MODELS["coconut"]["answer_extractor"](text) if "coconut" in MODELS else INVALID_ANSWER

    # 注意：这里要按 model_type 的 extractor 解析，后面会在主函数里修正
    final_rm = 0.0
    if use_final_rm:
        final_rm = score_particle_with_prm(
            prm=prm,
            prm_model_family=prm_model_family,
            prm_tokenizer=prm_tokenizer,
            tokenizer=tokenizer,
            full_ids=seq,
            full_embeds=full_embeds,
            latent_id=latent_id,
        )

    particle = ParticleState(
        input_ids=seq.detach().cpu(),
        inputs_embeds=full_embeds.detach().cpu(),
        cum_score=particle.cum_score,
        round_scores=particle.round_scores,
        final_score=particle.cum_score + final_score_alpha * final_rm,
        final_text=text,
        final_answer=answer,
    )
    return particle


def choose_final_particle(particles: List[ParticleState]) -> ParticleState:
    return sorted(
        particles,
        key=lambda x: (
            x.final_score if x.final_score is not None else -1e18,
            x.cum_score,
        ),
        reverse=True,
    )[0]


def main(
    model_type: Literal["coconut", "codi"] = "coconut",
    data_path: str = "data/gsm_test.json",
    output_path: str = "pf_v1_outputs.jsonl",
    num_particles: int = 8,
    branch_factor: int = 2,
    proposal_round_steps: str = "2,2,2",
    round_text_tokens: int = 3,
    final_latent_steps: int = 0,
    final_max_new_tokens: int = 256,
    sampling_by: Literal["dropout", "noise"] = "dropout",
    dropout_p: Optional[float] = 0.1,
    noise_std: Optional[float] = None,
    prm_id: str = "checkpoints/latentRM",
    prm_model_family: Literal["gpt2", "llama"] = "gpt2",
    resample_mode: Literal["topk"] = "topk",
    use_final_rm: bool = True,
    final_score_alpha: float = 1.0,
    model_dtype: Literal["bf16", "fp16", "fp32"] = "fp16",
):
    proposal_round_steps = parse_int_list(proposal_round_steps)

    model, tokenizer, latent_id = build_generator(
        model_type=model_type,
        model_dtype=model_dtype,
    )
    prm, prm_tokenizer = build_prm(
        prm_id=prm_id,
        prm_model_family=prm_model_family,
        generator_tokenizer=tokenizer,
        model_dtype=model_dtype,
    )

    data = json.load(open(data_path, "r", encoding="utf-8"))

    total = 0
    selected_correct = 0
    existence_correct = 0

    answer_extractor = MODELS[model_type]["answer_extractor"]

    with open(output_path, "w", encoding="utf-8") as fout:
        for ex in tqdm(data):
            gt = float(str(ex["answer"]).replace(",", ""))

            # init
            particles = [initial_particle(model, tokenizer, model_type, ex["question"])]

            # stepwise PF rounds
            for steps in proposal_round_steps:
                all_children = []
                for p in particles:
                    children = generate_children(
                        model=model,
                        tokenizer=tokenizer,
                        prm=prm,
                        prm_model_family=prm_model_family,
                        prm_tokenizer=prm_tokenizer,
                        particle=p,
                        latent_id=latent_id,
                        branch_factor=branch_factor,
                        round_latent_steps=steps,
                        round_text_tokens=round_text_tokens,
                        sampling_by=sampling_by,
                        dropout_p=dropout_p,
                        noise_std=noise_std,
                    )
                    all_children.extend(children)

                particles = resample_particles(
                    all_children,
                    num_particles=num_particles,
                    mode=resample_mode,
                )

            # final decode
            final_particles = []
            for p in particles:
                fp = final_decode_and_score(
                    model=model,
                    tokenizer=tokenizer,
                    prm=prm,
                    prm_model_family=prm_model_family,
                    prm_tokenizer=prm_tokenizer,
                    particle=p,
                    latent_id=latent_id,
                    final_latent_steps=final_latent_steps,
                    final_max_new_tokens=final_max_new_tokens,
                    use_final_rm=use_final_rm,
                    final_score_alpha=final_score_alpha,
                )
                fp.final_answer = answer_extractor(fp.final_text)
                final_particles.append(fp)

            chosen = choose_final_particle(final_particles)

            any_correct = any(p.final_answer == gt for p in final_particles)
            chosen_correct = chosen.final_answer == gt

            total += 1
            existence_correct += int(any_correct)
            selected_correct += int(chosen_correct)

            row = {
                "question": ex["question"],
                "gt_answer": gt,
                "chosen_answer": chosen.final_answer,
                "chosen_correct": chosen_correct,
                "exists_correct_particle": any_correct,
                "aggregation_gap_case": bool(any_correct and not chosen_correct),
                "proposal_round_steps": proposal_round_steps,
                "particles": [
                    {
                        "cum_score": p.cum_score,
                        "round_scores": p.round_scores,
                        "final_score": p.final_score,
                        "final_answer": p.final_answer,
                        "final_text": p.final_text,
                    }
                    for p in final_particles
                ],
            }
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Selection Accuracy: {selected_correct / total * 100:.2f}%")
    print(f"Candidate Existence Rate: {existence_correct / total * 100:.2f}%")
    print(f"Aggregation Gap: {(existence_correct - selected_correct) / total * 100:.2f}%")


if __name__ == "__main__":
    Fire(main)