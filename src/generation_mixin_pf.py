import torch
from dataclasses import dataclass
from typing import Optional, Callable, Union

from src.generation_mixin import (
    LatentGenerateDecoderOnlyOutput as BaseLatentGenerateDecoderOnlyOutput,
    LatentGenerationConfig as BaseLatentGenerationConfig,
    LatentGenerationMixin as BaseLatentGenerationMixin,
)
from src.utils import enable_dropout, disable_dropout, add_noise


@dataclass
class LatentGenerateDecoderOnlyOutputPF(BaseLatentGenerateDecoderOnlyOutput):
    particle_scores: Optional[torch.FloatTensor] = None


class LatentGenerationConfigPF(BaseLatentGenerationConfig):
    pf_enable: bool = False
    pf_num_particles: int = 8
    pf_branch_factor: int = 2
    pf_resample_every: int = 2
    pf_score_alpha: float = 1.0
    pf_final_score_alpha: float = 1.0

    def __init__(self, **kwargs):
        pf_enable = kwargs.get("pf_enable", False)
        if pf_enable:
            kwargs["num_return_sequences"] = 1
            kwargs["use_cache"] = False
        super().__init__(**kwargs)


class LatentGenerationMixinPF(BaseLatentGenerationMixin):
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
    ) -> Union[LatentGenerateDecoderOnlyOutputPF, torch.LongTensor]:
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
            raise ValueError("PF mode requires process_reward_model")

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

        pf_scores = torch.zeros(input_ids.size(0), dtype=torch.float32, device=input_ids.device)
        pf_latent_steps_since_resample = 0

        while self._has_unfinished_sequences(this_peer_finished, synced_gpus, device=input_ids.device):
            latent_sequences, latent_sequences_end = self.check_if_latent_sequence(
                input_ids,
                num_latents=generation_config.latent_length,
                max_num_latents=generation_config.max_latent_length,
            )

            if latent_sequences.any():
                if not (latent_sequences.all() or (~latent_sequences).all()):
                    raise ValueError("PF mode requires synchronized latent steps across particles")
                if generation_config.pf_branch_factor > 1:
                    input_ids, model_kwargs = self._pf_repeat_state(
                        input_ids, model_kwargs, generation_config.pf_branch_factor
                    )
                    unfinished_sequences = unfinished_sequences.repeat_interleave(generation_config.pf_branch_factor)
                    pf_scores = pf_scores.repeat_interleave(generation_config.pf_branch_factor)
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
                    enable_dropout(self)
                    dropout_on = True
                elif not latent_do_sample_with_dropout and dropout_on:
                    disable_dropout(self)
                    dropout_on = False
            else:
                if explicit_do_sample_with_dropout and not dropout_on:
                    enable_dropout(self)
                    dropout_on = True
                elif not explicit_do_sample_with_dropout and dropout_on:
                    disable_dropout(self)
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
                    next_embeds = add_noise(
                        next_embeds,
                        std=generation_config.noise_std,
                        mask=latent_sequences.unsqueeze(-1).expand_as(next_embeds),
                    )

            model_kwargs["inputs_embeds"] = torch.cat(
                [model_kwargs["inputs_embeds"], next_embeds[:, None, :]], dim=1
            )

            if latent_sequences.any():
                pf_latent_steps_since_resample += 1
                if pf_latent_steps_since_resample % generation_config.pf_resample_every == 0:
                    round_scores = process_reward_model(
                        input_ids=input_ids,
                        inputs_embeds=model_kwargs["inputs_embeds"],
                        latent_id=self.config.latent_id,
                    ).to(input_ids.device)
                    pf_scores = pf_scores + generation_config.pf_score_alpha * round_scores

                    k = min(generation_config.pf_num_particles, input_ids.size(0))
                    select_idx = torch.topk(pf_scores, k=k, dim=0).indices
                    input_ids, model_kwargs = self._pf_select_state(input_ids, model_kwargs, select_idx)
                    unfinished_sequences = unfinished_sequences.index_select(0, select_idx)
                    pf_scores = pf_scores.index_select(0, select_idx)

            if streamer is not None:
                streamer.put(next_tokens.cpu())

            unfinished_sequences = unfinished_sequences & ~stopping_criteria(input_ids, scores)
            this_peer_finished = unfinished_sequences.max() == 0
            cur_len += 1
            del outputs

        if streamer is not None:
            streamer.end()

        if pf_enabled:
            final_scores = process_reward_model(
                input_ids=input_ids,
                inputs_embeds=model_kwargs["inputs_embeds"],
                latent_id=self.config.latent_id,
            ).to(input_ids.device)
            pf_scores = pf_scores + generation_config.pf_final_score_alpha * final_scores

        if return_dict_in_generate:
            final_bs = input_ids.size(0)
            latent_indices = (input_ids == self.config.latent_id).nonzero()[:, 1]
            latent_indices = latent_indices.view(final_bs, generation_config.latent_length)
            if latent_indices.unique(dim=0).shape[0] == 1:
                if generation_config.concat_inputs:
                    latent_thoughts = model_kwargs["inputs_embeds"][:, : latent_indices[0][-1] + 1]
                else:
                    latent_thoughts = model_kwargs["inputs_embeds"][:, latent_indices[0][0]: latent_indices[0][-1] + 1]
            else:
                latent_thoughts = []
                lengths = set()
                for b in range(final_bs):
                    first_latent_idx = latent_indices[b][0]
                    last_latent_idx = latent_indices[b][-1]
                    length = last_latent_idx - first_latent_idx + 1
                    lengths.add(length)
                    latent_thoughts.append(model_kwargs["inputs_embeds"][b, first_latent_idx: last_latent_idx + 1])
                if len(lengths) == 1:
                    latent_thoughts = torch.stack(latent_thoughts, dim=0)
                else:
                    min_length = min(lengths)
                    latent_thoughts = [latent_thoughts[b][:min_length] for b in range(final_bs)]
                    latent_thoughts = torch.stack(latent_thoughts, dim=0)
            return LatentGenerateDecoderOnlyOutputPF(
                sequences=input_ids,
                sequences_embeds=model_kwargs["inputs_embeds"],
                scores=scores,
                logits=raw_logits,
                attentions=decoder_attentions,
                hidden_states=decoder_hidden_states,
                past_key_values=model_kwargs.get("past_key_values"),
                latent_thoughts=latent_thoughts,
                particle_scores=pf_scores,
            )
        return input_ids