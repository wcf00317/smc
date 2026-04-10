import json
from dataclasses import dataclass
from typing import Optional, Callable, Union, Literal

import torch
import torch.nn.functional as F
from fire import Fire
from tqdm import tqdm
from transformers import AutoTokenizer

from src.generation_mixin import (
    LatentGenerateDecoderOnlyOutput as BaseLatentGenerateDecoderOnlyOutput,
    LatentGenerationConfig as BaseLatentGenerationConfig,
    LatentGenerationMixin as BaseLatentGenerationMixin,
)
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


@dataclass
class LatentGenerateDecoderOnlyOutputPFV2(BaseLatentGenerateDecoderOnlyOutput):
    particle_scores: Optional[torch.FloatTensor] = None
    particle_rank_scores: Optional[torch.FloatTensor] = None


class LatentGenerationConfigPFV2(BaseLatentGenerationConfig):
    pf_enable: bool = False
    pf_num_particles: int = 8
    pf_branch_factor: int = 2
    pf_resample_every: int = 2
    pf_warmup_steps: int = 2
    pf_score_alpha: float = 0.5
    pf_final_score_alpha: float = 1.0
    pf_elite_ratio: float = 0.25
    pf_resample_temperature: float = 1.5
    pf_score_mode: Literal["mean", "sum"] = "mean"

    def __init__(self, **kwargs):
        pf_enable = kwargs.get("pf_enable", False)
        if pf_enable:
            kwargs["num_return_sequences"] = 1
            kwargs["use_cache"] = False
        super().__init__(**kwargs)


class LatentGenerationMixinPFV2(BaseLatentGenerationMixin):
    def generate(self, *args, process_reward_model: Optional[Callable] = None, **kwargs):
        self._pf_process_reward_model = process_reward_model
        try:
            return super().generate(*args, process_reward_model=process_reward_model, **kwargs)
        finally:
            self._pf_process_reward_model = None

    def _pf_select_state(self, input_ids, model_kwargs, select_idx):
        new_input_ids = input_ids.index_select(0, select_idx)
        old_bs = input_ids.size(0)
        new_kwargs = {}
        for k, v in model_kwargs.items():
            if torch.is_tensor(v) and v.dim() > 0 and v.size(0) == old_bs:
                new_kwargs[k] = v.index_select(0, select_idx)
            else:
                new_kwargs[k] = v
        return new_input_ids, new_kwargs

    def _pf_repeat_state(self, input_ids, model_kwargs, repeat_size: int):
        idx = torch.arange(input_ids.size(0), device=input_ids.device).repeat_interleave(repeat_size)
        return self._pf_select_state(input_ids, model_kwargs, idx)

    def _pf_compute_rank_scores(self, score_sum, score_count, mode="mean"):
        if mode == "sum":
            return score_sum
        return score_sum / torch.clamp(score_count, min=1.0)

    def _pf_soft_resample_indices(
        self,
        rank_scores: torch.Tensor,
        k: int,
        elite_ratio: float = 0.25,
        temperature: float = 1.5,
    ):
        n = rank_scores.size(0)
        if k >= n:
            return torch.arange(n, device=rank_scores.device)

        elite_k = max(1, int(round(k * elite_ratio)))
        elite_k = min(elite_k, k)

        topk = torch.topk(rank_scores, k=min(elite_k, n), dim=0)
        elite_idx = topk.indices

        remaining = k - elite_idx.numel()
        if remaining <= 0:
            return elite_idx

        scaled = rank_scores / max(float(temperature), 1e-6)
        probs = F.softmax(scaled, dim=0)

        probs = probs.clone()
        probs[elite_idx] = 0.0
        if probs.sum() <= 0:
            # fallback: 用 topk 补齐
            all_top = torch.topk(rank_scores, k=k, dim=0).indices
            return all_top

        probs = probs / probs.sum()

        num_candidates = (probs > 0).sum().item()
        replace = remaining > num_candidates
        sampled_idx = torch.multinomial(probs, num_samples=remaining, replacement=replace)

        select_idx = torch.cat([elite_idx, sampled_idx], dim=0)

        # 去重后若不够，用 topk 补齐
        uniq = torch.unique(select_idx, sorted=False)
        if uniq.numel() < k:
            all_top = torch.topk(rank_scores, k=min(n, k * 2), dim=0).indices
            mask = torch.ones(n, dtype=torch.bool, device=rank_scores.device)
            mask[uniq] = False
            fill = all_top[mask[all_top]]
            need = k - uniq.numel()
            uniq = torch.cat([uniq, fill[:need]], dim=0)

        return uniq[:k]

    def _sample(
        self,
        input_ids: torch.LongTensor,
        logits_processor,
        stopping_criteria,
        generation_config,
        synced_gpus: bool,
        streamer,
        input_embeds: Optional[torch.FloatTensor] = None,
        process_reward_model: Optional[Callable] = None,
        **model_kwargs,
    ) -> Union[LatentGenerateDecoderOnlyOutputPFV2, torch.LongTensor]:
        if process_reward_model is None:
            process_reward_model = getattr(self, "_pf_process_reward_model", None)

        pf_enabled = getattr(generation_config, "pf_enable", False)
        if not pf_enabled:
            return super()._sample(
                input_ids,
                logits_processor=logits_processor,
                stopping_criteria=stopping_criteria,
                generation_config=generation_config,
                synced_gpus=synced_gpus,
                streamer=streamer,
                input_embeds=input_embeds,
                process_reward_model=process_reward_model,
                **model_kwargs,
            )
        if process_reward_model is None:
            raise ValueError("PF-v2 mode requires process_reward_model")

        pad_token_id = generation_config._pad_token_tensor
        output_attentions = generation_config.output_attentions
        output_hidden_states = generation_config.output_hidden_states
        output_scores = generation_config.output_scores
        output_logits = generation_config.output_logits
        return_dict_in_generate = generation_config.return_dict_in_generate
        has_eos_stopping_criteria = any(hasattr(criteria, "eos_token_id") for criteria in stopping_criteria)
        explicit_do_sample = generation_config.explicit_do_sample

        scores = () if (return_dict_in_generate and output_scores) else None
        raw_logits = () if (return_dict_in_generate and output_logits) else None
        decoder_attentions = () if (return_dict_in_generate and output_attentions) else None
        decoder_hidden_states = () if (return_dict_in_generate and output_hidden_states) else None

        batch_size, cur_len = input_ids.shape[:2]
        this_peer_finished = False
        unfinished_sequences = torch.ones(batch_size, dtype=torch.long, device=input_ids.device)
        model_kwargs = self._get_initial_cache_position(cur_len, input_ids.device, model_kwargs)
        model_kwargs["use_cache"] = False

        model_forward = self.__call__
        is_prefill = True

        if "inputs_embeds" not in model_kwargs:
            if input_embeds is None:
                model_kwargs["inputs_embeds"] = self.get_input_embeddings()(
                    torch.where(input_ids == self.config.latent_id, 0, input_ids)
                )
            else:
                model_kwargs["inputs_embeds"] = input_embeds

        dropout_on = False
        explicit_do_sample_with_dropout = (
            generation_config.explicit_do_sample_by == "dropout"
        ) and generation_config.explicit_do_sample
        latent_do_sample_with_dropout = (
            generation_config.latent_do_sample_by == "dropout"
        ) and generation_config.latent_do_sample

        pf_score_sum = torch.zeros(input_ids.size(0), dtype=torch.float32, device=input_ids.device)
        pf_score_count = torch.zeros(input_ids.size(0), dtype=torch.float32, device=input_ids.device)
        pf_total_latent_steps = 0
        pf_steps_since_last_resample = 0

        while self._has_unfinished_sequences(this_peer_finished, synced_gpus, device=input_ids.device):
            latent_sequences, latent_sequences_end = self.check_if_latent_sequence(
                input_ids,
                num_latents=generation_config.latent_length,
                max_num_latents=generation_config.max_latent_length,
            )

            # PF-v2: 在 latent 区间开始时做 branching
            if latent_sequences.any():
                if not (latent_sequences.all() or (~latent_sequences).all()):
                    raise ValueError("PF-v2 currently requires synchronized latent steps across particles")
                if generation_config.pf_branch_factor > 1:
                    input_ids, model_kwargs = self._pf_repeat_state(
                        input_ids, model_kwargs, generation_config.pf_branch_factor
                    )
                    unfinished_sequences = unfinished_sequences.repeat_interleave(generation_config.pf_branch_factor)
                    pf_score_sum = pf_score_sum.repeat_interleave(generation_config.pf_branch_factor)
                    pf_score_count = pf_score_count.repeat_interleave(generation_config.pf_branch_factor)
                    latent_sequences, latent_sequences_end = self.check_if_latent_sequence(
                        input_ids,
                        num_latents=generation_config.latent_length,
                        max_num_latents=generation_config.max_latent_length,
                    )

            model_inputs = self.prepare_inputs_for_generation(**model_kwargs)
            model_inputs.update({"output_attentions": output_attentions} if output_attentions else {})

            if latent_do_sample_with_dropout and not explicit_do_sample_with_dropout:
                if not (latent_sequences.all() or (~latent_sequences).all()):
                    raise ValueError("latent_sequences should be all True or all False")

            if latent_sequences.any():
                if latent_do_sample_with_dropout and not dropout_on:
                    for module in self.modules():
                        if isinstance(module, torch.nn.Dropout):
                            module.train()
                    dropout_on = True
                elif not latent_do_sample_with_dropout and dropout_on:
                    for module in self.modules():
                        if isinstance(module, torch.nn.Dropout):
                            module.eval()
                    dropout_on = False
            else:
                if explicit_do_sample_with_dropout and not dropout_on:
                    for module in self.modules():
                        if isinstance(module, torch.nn.Dropout):
                            module.train()
                    dropout_on = True
                elif not explicit_do_sample_with_dropout and dropout_on:
                    for module in self.modules():
                        if isinstance(module, torch.nn.Dropout):
                            module.eval()
                    dropout_on = False

            if is_prefill:
                outputs = self(**model_inputs, return_dict=True, output_hidden_states=True)
                is_prefill = False
            else:
                outputs = model_forward(**model_inputs, return_dict=True, output_hidden_states=True)

            model_kwargs = self._update_model_kwargs_for_generation(
                outputs,
                model_kwargs,
                is_encoder_decoder=False,
            )
            if synced_gpus and this_peer_finished:
                continue

            next_token_logits = outputs.logits[:, -1, :].to(copy=True, dtype=torch.float32, device=input_ids.device)
            next_token_scores = logits_processor(input_ids, next_token_logits)

            if return_dict_in_generate:
                if output_logits:
                    raw_logits += (next_token_logits,)
                if output_scores:
                    scores += (next_token_scores.softmax(dim=-1),)
                if output_attentions:
                    decoder_attentions += (outputs.attentions,)
                if output_hidden_states:
                    decoder_hidden_states += (outputs.hidden_states,)

            if explicit_do_sample and generation_config.explicit_do_sample_by == "vocab":
                probs = torch.nn.functional.softmax(next_token_scores, dim=-1)
                next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)
            else:
                next_tokens = torch.argmax(next_token_scores, dim=-1)

            if has_eos_stopping_criteria:
                next_tokens = next_tokens * unfinished_sequences + pad_token_id * (1 - unfinished_sequences)

            if latent_sequences_end is not None:
                next_tokens = torch.where(latent_sequences, self.config.latent_id, next_tokens)
                next_tokens = torch.where(latent_sequences_end, self.config.latent_end_id, next_tokens)
            else:
                latent_sequences_end = next_tokens == self.config.latent_end_id
                latent_sequences = torch.logical_and(~latent_sequences_end, latent_sequences)
                next_tokens = torch.where(latent_sequences, self.config.latent_id, next_tokens)

            input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)

            next_embeds = self.get_input_embeddings()(
                torch.where(next_tokens == self.config.latent_id, 0, next_tokens)
            )
            if latent_sequences.any():
                last_layer_hidden_states = outputs.hidden_states[-1]
                new_token_embedding = last_layer_hidden_states[:, -1, :]
                next_embeds[latent_sequences] = new_token_embedding[latent_sequences]
                if generation_config.latent_do_sample_by == "noise":
                    from src.utils import add_noise
                    next_embeds = add_noise(
                        next_embeds,
                        std=generation_config.noise_std,
                        mask=latent_sequences.unsqueeze(-1).expand_as(next_embeds),
                    )

            model_kwargs["inputs_embeds"] = torch.cat(
                [model_kwargs["inputs_embeds"], next_embeds[:, None, :]], dim=1
            )

            # ===== PF-v2: delayed + soft posterior filtering =====
            if latent_sequences.any():
                pf_total_latent_steps += 1
                pf_steps_since_last_resample += 1

                round_scores = process_reward_model(
                    input_ids=input_ids,
                    inputs_embeds=model_kwargs["inputs_embeds"],
                    latent_id=self.config.latent_id,
                ).to(input_ids.device)

                pf_score_sum = pf_score_sum + generation_config.pf_score_alpha * round_scores
                pf_score_count = pf_score_count + 1.0

                should_resample = (
                    pf_total_latent_steps >= generation_config.pf_warmup_steps
                    and pf_steps_since_last_resample >= generation_config.pf_resample_every
                )

                if should_resample:
                    rank_scores = self._pf_compute_rank_scores(
                        pf_score_sum,
                        pf_score_count,
                        mode=generation_config.pf_score_mode,
                    )

                    k = min(generation_config.pf_num_particles, input_ids.size(0))
                    select_idx = self._pf_soft_resample_indices(
                        rank_scores=rank_scores,
                        k=k,
                        elite_ratio=generation_config.pf_elite_ratio,
                        temperature=generation_config.pf_resample_temperature,
                    )

                    input_ids, model_kwargs = self._pf_select_state(input_ids, model_kwargs, select_idx)
                    unfinished_sequences = unfinished_sequences.index_select(0, select_idx)
                    pf_score_sum = pf_score_sum.index_select(0, select_idx)
                    pf_score_count = pf_score_count.index_select(0, select_idx)

                    pf_steps_since_last_resample = 0

            if streamer is not None:
                streamer.put(next_tokens.cpu())

            unfinished_sequences = unfinished_sequences & ~stopping_criteria(input_ids, scores)
            this_peer_finished = unfinished_sequences.max() == 0
            cur_len += 1
            del outputs

        if streamer is not None:
            streamer.end()

        final_rank_scores = self._pf_compute_rank_scores(
            pf_score_sum,
            pf_score_count,
            mode=generation_config.pf_score_mode,
        )

        final_scores = process_reward_model(
            input_ids=input_ids,
            inputs_embeds=model_kwargs["inputs_embeds"],
            latent_id=self.config.latent_id,
        ).to(input_ids.device)

        particle_scores = final_rank_scores + generation_config.pf_final_score_alpha * final_scores

        if return_dict_in_generate:
            return LatentGenerateDecoderOnlyOutputPFV2(
                sequences=input_ids,
                sequences_embeds=model_kwargs["inputs_embeds"],
                scores=scores,
                logits=raw_logits,
                attentions=decoder_attentions,
                hidden_states=decoder_hidden_states,
                past_key_values=model_kwargs.get("past_key_values"),
                latent_thoughts=None,
                particle_scores=particle_scores,
                particle_rank_scores=final_rank_scores,
            )
        return input_ids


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

    class LatentGPT2LMHeadModel(MODELS[model_type]["class"], LatentGenerationMixinPFV2):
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
    output_path: str = "pf_v2_outputs.jsonl",
    latent_length: int = 6,
    max_new_tokens: int = 256,
    sampling_by: Literal["dropout", "noise"] = "dropout",
    dropout_p: Optional[float] = 0.1,
    noise_std: Optional[float] = None,
    prm_id: str = "checkpoints/latentRM",
    prm_model_family: Literal["gpt2", "llama"] = "gpt2",
    pf_num_particles: int = 8,
    pf_branch_factor: int = 2,
    pf_resample_every: int = 3,
    pf_warmup_steps: int = 3,
    pf_score_alpha: float = 0.4,
    pf_final_score_alpha: float = 1.5,
    pf_elite_ratio: float = 0.25,
    pf_resample_temperature: float = 1.5,
    pf_score_mode: Literal["mean", "sum"] = "mean",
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

            gen_cfg = LatentGenerationConfigPFV2(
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
                pf_warmup_steps=pf_warmup_steps,
                pf_score_alpha=pf_score_alpha,
                pf_final_score_alpha=pf_final_score_alpha,
                pf_elite_ratio=pf_elite_ratio,
                pf_resample_temperature=pf_resample_temperature,
                pf_score_mode=pf_score_mode,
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
                    {
                        "score": float(scores[i].item()),
                        "answer": answers[i],
                        "text": texts[i],
                    }
                    for i in range(len(texts))
                ],
            }
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Selection Accuracy: {selected_correct / total * 100:.2f}%")
    print(f"Candidate Existence Rate: {existence_correct / total * 100:.2f}%")
    print(f"Aggregation Gap: {(existence_correct - selected_correct) / total * 100:.2f}%")


if __name__ == "__main__":
    Fire(main)