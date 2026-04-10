import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from statistics import mean, median
from typing import Literal, Optional

import torch
from fire import Fire
from tqdm import tqdm
from transformers import AutoTokenizer

from src.generation_mixin import LatentGenerationMixin, LatentGenerationConfig
from src.paths import MODELS
from src.models.gpt2 import COCONUTGPT2ForTokenClassification
from src.models.llama import COCONUTLlamaForTokenClassification

INVALID_ANSWER = float("inf")


@dataclass
class Particle:
    text: str
    parsed_answer: float
    score: float
    support: int
    latent_norm: Optional[float] = None
    particle_id: int = -1
    rm_score_raw: Optional[float] = None


@dataclass
class ExampleSummary:
    question: str
    gt_answer: float
    chosen_answer: float
    chosen_correct: bool
    exists_correct_particle: bool
    aggregation_gap_case: bool
    proposal_failure_case: bool
    failure_type: str
    unique_answer_count: int
    invalid_particle_count: int
    chosen_support: int
    chosen_score: float
    vote_margin: int
    correct_answer_support: int
    correct_answer_best_score: Optional[float]
    particles: list


def is_invalid_answer(x: float) -> bool:
    return isinstance(x, float) and math.isinf(x)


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
    return model, tokenizer, latent_id, start_id, end_id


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


def compute_rm_scores(texts, latent_thoughts, prm, prm_tokenizer, prm_model_family: str, temperature: float):
    if prm_model_family == "llama":
        prm_input_texts = []
        for text in texts:
            splited = text.split("\n")
            question = splited[0]
            answer = "\n".join(splited[1:])
            prm_input_texts.append(
                prm_tokenizer.apply_chat_template(
                    [
                        {"role": "user", "content": question},
                        {"role": "assistant", "content": answer},
                    ],
                    tokenize=False,
                )
            )
        inputs = prm_tokenizer(prm_input_texts, return_tensors="pt", padding=True)
    else:
        inputs = prm_tokenizer(texts, return_tensors="pt", padding=True)

    logits = prm(
        input_ids=inputs["input_ids"].to(prm.device),
        attention_mask=inputs["attention_mask"].to(prm.device),
        latent_embeds=latent_thoughts.to(prm.device),
        return_dict=True,
    ).logits.squeeze(-1)

    mask = (inputs["input_ids"] == prm.config.latent_id).to(prm.device)
    raw_scores = torch.where(mask, logits, 0).sum(dim=-1)
    weights = torch.softmax(raw_scores / max(temperature, 1e-6), dim=-1)
    return raw_scores.detach().cpu().tolist(), weights.detach().cpu().tolist()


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
    score_mode: Literal["support", "latentrm"] = "latentrm",
    prm=None,
    prm_tokenizer=None,
    prm_model_family: Literal["gpt2", "llama"] = "gpt2",
    rm_temperature: float = 1.0,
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
    latent_thoughts = getattr(outputs, "latent_thoughts", None)

    raw_rm_scores = [None] * len(texts)
    score_weights = [None] * len(texts)
    if score_mode == "latentrm":
        if prm is None or prm_tokenizer is None or latent_thoughts is None:
            raise ValueError("latentrm mode requires prm, prm_tokenizer, and latent_thoughts")
        raw_rm_scores, score_weights = compute_rm_scores(
            texts=texts,
            latent_thoughts=latent_thoughts,
            prm=prm,
            prm_tokenizer=prm_tokenizer,
            prm_model_family=prm_model_family,
            temperature=rm_temperature,
        )

    particles = []
    for i, (text, ans) in enumerate(zip(texts, answers)):
        support = counts[ans]
        if score_mode == "support":
            score = support / k
            raw_rm = None
        else:
            score = float(score_weights[i])
            raw_rm = float(raw_rm_scores[i])

        latent_norm = None
        if latent_thoughts is not None and isinstance(latent_thoughts, torch.Tensor):
            latent_norm = float(latent_thoughts[i].norm(dim=-1).mean().item())

        particles.append(
            Particle(
                text=text,
                parsed_answer=ans,
                score=score,
                support=support,
                latent_norm=latent_norm,
                particle_id=i,
                rm_score_raw=raw_rm,
            )
        )

    return particles


def aggregate_particles(
    particles,
    mode: Literal["top1", "vote", "best_score", "oracle"] = "best_score",
    gt_answer: Optional[float] = None,
):
    if mode == "top1":
        return particles[0]

    if mode == "best_score":
        return sorted(
            particles,
            key=lambda x: (x.score, x.support, not is_invalid_answer(x.parsed_answer), -x.particle_id),
            reverse=True,
        )[0]

    if mode == "oracle":
        if gt_answer is None:
            raise ValueError("oracle mode requires gt_answer")
        correct = [p for p in particles if p.parsed_answer == gt_answer]
        if correct:
            return sorted(correct, key=lambda x: (x.score, x.support, -x.particle_id), reverse=True)[0]
        return particles[0]

    ans2score = defaultdict(float)
    ans2best_particle = {}
    ans2support = Counter()
    for p in particles:
        ans2score[p.parsed_answer] += p.score
        ans2support[p.parsed_answer] += 1
        if p.parsed_answer not in ans2best_particle or p.score > ans2best_particle[p.parsed_answer].score:
            ans2best_particle[p.parsed_answer] = p

    best_answer = sorted(
        ans2score.items(),
        key=lambda x: (x[1], ans2support[x[0]], not is_invalid_answer(x[0])),
        reverse=True,
    )[0][0]
    return ans2best_particle[best_answer]


def vote_margin(particles) -> int:
    counts = Counter(p.parsed_answer for p in particles)
    ordered = counts.most_common(2)
    if len(ordered) == 0:
        return 0
    if len(ordered) == 1:
        return ordered[0][1]
    return ordered[0][1] - ordered[1][1]


def summarize_example(ex, particles, chosen) -> ExampleSummary:
    gt = float(str(ex["answer"]).replace(",", ""))
    answer_counts = Counter(p.parsed_answer for p in particles)
    correct_particles = [p for p in particles if p.parsed_answer == gt]
    invalid_count = sum(1 for p in particles if is_invalid_answer(p.parsed_answer))
    any_correct = len(correct_particles) > 0
    chosen_correct = chosen.parsed_answer == gt

    if chosen_correct:
        failure_type = "success"
    elif any_correct:
        failure_type = "aggregation_failure"
    else:
        failure_type = "proposal_failure"

    correct_best_score = None
    if correct_particles:
        correct_best_score = max(p.score for p in correct_particles)

    return ExampleSummary(
        question=ex["question"],
        gt_answer=gt,
        chosen_answer=chosen.parsed_answer,
        chosen_correct=chosen_correct,
        exists_correct_particle=any_correct,
        aggregation_gap_case=bool(any_correct and not chosen_correct),
        proposal_failure_case=bool(not any_correct),
        failure_type=failure_type,
        unique_answer_count=len(answer_counts),
        invalid_particle_count=invalid_count,
        chosen_support=chosen.support,
        chosen_score=chosen.score,
        vote_margin=vote_margin(particles),
        correct_answer_support=answer_counts.get(gt, 0),
        correct_answer_best_score=correct_best_score,
        particles=[asdict(p) for p in particles],
    )


def make_summary(rows, model_type: str, k: int, aggregate_mode: str, score_mode: str):
    total = len(rows)
    selected_correct = sum(r["chosen_correct"] for r in rows)
    existence_correct = sum(r["exists_correct_particle"] for r in rows)
    aggregation_failures = sum(r["aggregation_gap_case"] for r in rows)
    proposal_failures = sum(r["proposal_failure_case"] for r in rows)

    correct_supports = [r["correct_answer_support"] for r in rows if r["exists_correct_particle"]]
    vote_margins = [r["vote_margin"] for r in rows]
    unique_answers = [r["unique_answer_count"] for r in rows]
    invalid_counts = [r["invalid_particle_count"] for r in rows]

    support_hist = Counter(r["correct_answer_support"] for r in rows if r["exists_correct_particle"])
    failure_hist = Counter(r["failure_type"] for r in rows)

    return {
        "model_type": model_type,
        "k": k,
        "aggregate_mode": aggregate_mode,
        "score_mode": score_mode,
        "total": total,
        "selection_accuracy": round(100.0 * selected_correct / total, 4),
        "candidate_existence_rate": round(100.0 * existence_correct / total, 4),
        "aggregation_gap": round(100.0 * (existence_correct - selected_correct) / total, 4),
        "proposal_failure_rate": round(100.0 * proposal_failures / total, 4),
        "aggregation_failure_rate": round(100.0 * aggregation_failures / total, 4),
        "avg_unique_answers": round(mean(unique_answers), 4),
        "avg_invalid_particles": round(mean(invalid_counts), 4),
        "avg_vote_margin": round(mean(vote_margins), 4),
        "avg_correct_support_when_exists": round(mean(correct_supports), 4) if correct_supports else None,
        "median_correct_support_when_exists": round(median(correct_supports), 4) if correct_supports else None,
        "failure_histogram": dict(failure_hist),
        "correct_support_histogram": dict(sorted(support_hist.items())),
    }


def write_markdown_summary(summary: dict, md_path: Path):
    text = f"""# Particle Probe RM Summary\n\n| Metric | Value |\n|---|---:|\n| model_type | {summary['model_type']} |\n| k | {summary['k']} |\n| aggregate_mode | {summary['aggregate_mode']} |\n| score_mode | {summary['score_mode']} |\n| Selection Accuracy (%) | {summary['selection_accuracy']} |\n| Candidate Existence Rate (%) | {summary['candidate_existence_rate']} |\n| Aggregation Gap (%) | {summary['aggregation_gap']} |\n| Proposal Failure Rate (%) | {summary['proposal_failure_rate']} |\n| Aggregation Failure Rate (%) | {summary['aggregation_failure_rate']} |\n| Avg Unique Answers | {summary['avg_unique_answers']} |\n| Avg Invalid Particles | {summary['avg_invalid_particles']} |\n| Avg Vote Margin | {summary['avg_vote_margin']} |\n| Avg Correct Support (exists only) | {summary['avg_correct_support_when_exists']} |\n| Median Correct Support (exists only) | {summary['median_correct_support_when_exists']} |\n\n## Failure Histogram\n\n```json\n{json.dumps(summary['failure_histogram'], ensure_ascii=False, indent=2)}\n```\n\n## Correct Support Histogram\n\n```json\n{json.dumps(summary['correct_support_histogram'], ensure_ascii=False, indent=2)}\n```\n"""
    md_path.write_text(text, encoding="utf-8")


def parse_ks(ks):
    if isinstance(ks, int):
        return [ks]
    if isinstance(ks, str):
        return [int(x.strip()) for x in ks.split(",") if x.strip()]
    if isinstance(ks, (tuple, list)):
        out = []
        for item in ks:
            if isinstance(item, int):
                out.append(item)
            elif isinstance(item, str):
                out.extend(int(x.strip()) for x in item.split(",") if x.strip())
            else:
                out.append(int(item))
        return out
    return [int(ks)]


def run_single_k(
    model,
    tokenizer,
    prm,
    prm_tokenizer,
    prm_model_family: str,
    model_type: str,
    data,
    output_path: Path,
    k: int,
    latent_length: int,
    max_new_tokens: int,
    sampling_by: str,
    dropout_p: Optional[float],
    noise_std: Optional[float],
    aggregate_mode: str,
    score_mode: str,
    rm_temperature: float,
):
    rows = []
    with output_path.open("w", encoding="utf-8") as fout:
        for ex in tqdm(data, desc=f"k={k}"):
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
                score_mode=score_mode,
                prm=prm,
                prm_tokenizer=prm_tokenizer,
                prm_model_family=prm_model_family,
                rm_temperature=rm_temperature,
            )
            gt = float(str(ex["answer"]).replace(",", ""))
            chosen = aggregate_particles(particles, mode=aggregate_mode, gt_answer=gt)
            row = asdict(summarize_example(ex, particles, chosen))
            rows.append(row)
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
    return rows


def main(
    model_type: Literal["coconut", "codi"] = "coconut",
    data_path: str = "data/gsm_test.json",
    output_dir: str = "particle_probe_rm_outputs",
    ks: str = "8",
    latent_length: int = 6,
    max_new_tokens: int = 256,
    sampling_by: Literal["dropout", "noise"] = "dropout",
    dropout_p: Optional[float] = 0.1,
    noise_std: Optional[float] = None,
    aggregate_mode: Literal["top1", "vote", "best_score", "oracle"] = "best_score",
    score_mode: Literal["latentrm", "support"] = "latentrm",
    prm_id: str = "checkpoints/latentRM",
    prm_model_family: Literal["gpt2", "llama"] = "gpt2",
    rm_temperature: float = 1.0,
    model_dtype: Literal["bf16", "fp16", "fp32"] = "fp16",
):
    data = json.load(open(data_path, "r", encoding="utf-8"))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer, _, _, _ = build_generator(model_type=model_type, model_dtype=model_dtype)
    prm, prm_tokenizer = build_prm(
        prm_id=prm_id,
        prm_model_family=prm_model_family,
        generator_tokenizer=tokenizer,
        model_dtype=model_dtype,
    ) if score_mode == 'latentrm' else (None, None)

    for k in parse_ks(ks):
        stem = f"{model_type}_k{k}_{sampling_by}_{aggregate_mode}_{score_mode}"
        jsonl_path = output_dir / f"{stem}.jsonl"
        summary_path = output_dir / f"{stem}.summary.json"
        md_path = output_dir / f"{stem}.summary.md"

        rows = run_single_k(
            model=model,
            tokenizer=tokenizer,
            prm=prm,
            prm_tokenizer=prm_tokenizer,
            prm_model_family=prm_model_family,
            model_type=model_type,
            data=data,
            output_path=jsonl_path,
            k=k,
            latent_length=latent_length,
            max_new_tokens=max_new_tokens,
            sampling_by=sampling_by,
            dropout_p=dropout_p,
            noise_std=noise_std,
            aggregate_mode=aggregate_mode,
            score_mode=score_mode,
            rm_temperature=rm_temperature,
        )
        summary = make_summary(rows, model_type, k, aggregate_mode, score_mode)
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
        write_markdown_summary(summary, md_path)

        print(f"[{stem}] Selection Accuracy: {summary['selection_accuracy']:.2f}%")
        print(f"[{stem}] Candidate Existence Rate: {summary['candidate_existence_rate']:.2f}%")
        print(f"[{stem}] Aggregation Gap: {summary['aggregation_gap']:.2f}%")
        print(f"[{stem}] Proposal Failure Rate: {summary['proposal_failure_rate']:.2f}%")
        print(f"[{stem}] Aggregation Failure Rate: {summary['aggregation_failure_rate']:.2f}%")
        print(f"Saved: {jsonl_path}")
        print(f"Saved: {summary_path}")
        print(f"Saved: {md_path}")


if __name__ == '__main__':
    Fire(main)
