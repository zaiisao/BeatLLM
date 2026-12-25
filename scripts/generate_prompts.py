"""Generate multilingual BeatLLM question candidates with the existing Qwen LLM."""
import argparse
import json
import math
from pathlib import Path

import torch
from transformers import set_seed

from beatllm.model import load_llm
from beatllm.tasks import QUESTIONS

TRAIN_LANGUAGES = ("en", "ko", "zh", "ja", "es", "fr", "de", "pt", "ar", "hi")
EVALUATION_LANGUAGES = TRAIN_LANGUAGES + ("it", "vi")
LANGUAGE_NAMES = {
    "en": "English",
    "ko": "Korean",
    "zh": "Mandarin Chinese in simplified characters",
    "ja": "Japanese",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "pt": "Portuguese",
    "ar": "Arabic",
    "hi": "Hindi",
    "it": "Italian",
    "vi": "Vietnamese",
}
TASK_FORMATS = {
    "beat_list": "Use ascending beat timestamps in seconds with two decimal places, separated by commas. Return NONE if there are no beats.",
    "downbeat_list": "Use ascending downbeat timestamps in seconds with two decimal places, separated by commas. Return NONE if there are no downbeats.",
    "joint_list": "Use one chronological event per line as a two-decimal timestamp followed by ': DB' for a downbeat or ': B' for another beat. Keep DB and B exactly as written. Return NONE if empty.",
    "overall_tempo": "Ask for the overall beat tempo as a numeric BPM value with one decimal place and no extra text.",
    "beats_per_complete_bar": "Ask for the number of annotated beats in each complete bar fully inside the excerpt, in chronological order. Complete bars are bounded by consecutive downbeats in the excerpt. Return only the comma-separated counts; this is not a time-signature question.",
}


def normalize_instruction(instruction):
    return " ".join(instruction.split()).casefold()


def make_generation_request(task, language, split, count, retry, avoid_prompts):
    language_name = LANGUAGE_NAMES[language]
    source_question = QUESTIONS[task]
    format_notes = TASK_FORMATS[task]
    if split == "evaluation":
        split_note = (
            "Create a fresh evaluation batch independently. Do not treat it as a random split of training prompts. "
            "Use distinct natural formulations, not repeated boilerplate."
        )
    else:
        split_note = "Create reusable training prompt candidates."

    retry_note = ""
    if retry:
        retry_note = " The previous batch did not provide enough new valid candidates; make this batch fresh and distinct."
    avoid_note = ""
    if avoid_prompts:
        avoid_list = json.dumps(avoid_prompts, ensure_ascii=False)
        avoid_note = (
            " Do not repeat any exact instruction in this already-used list: "
            f"{avoid_list}"
        )

    return f"""Write exactly {count} diverse standalone user instructions in {language_name} for the task below.

Authoritative task question: {source_question}
Answer-format details: {format_notes}

Preserve exactly the same requested information, scope, and answer constraints as the authoritative task question. Keep literal markers such as B, DB, and NONE in uppercase Latin letters; never translate them. Write idiomatically in {language_name}, composing independently in that language rather than translating a fixed English phrasing. Vary wording, sentence shape, length, and formality naturally, including direct and indirect requests where appropriate. Avoid artificial scenarios, irrelevant background, extra subtasks, answers, annotations, and recording-specific details. Each instruction must be reusable across recordings.

{split_note}{retry_note}{avoid_note}
Return only one valid JSON object of this exact shape: {{\"prompts\": [\"instruction 1\", \"instruction 2\"]}}. Include exactly {count} strings and no other fields or prose."""


def parse_prompts(response):
    try:
        result = json.loads(response)
    except json.JSONDecodeError:
        return None
    if not isinstance(result, dict) or set(result) != {"prompts"}:
        return None
    if not isinstance(result["prompts"], list):
        return None
    return result["prompts"]


def generate_batch(model, tokenizer, request, device, max_new_tokens, temperature, top_p):
    encoded = tokenizer.apply_chat_template(
        [{"role": "user", "content": request}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_tensors="pt",
    )
    if isinstance(encoded, torch.Tensor):
        input_ids = encoded.to(device)
        attention_mask = torch.ones_like(input_ids)
    else:
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded.get(
            "attention_mask", torch.ones_like(encoded["input_ids"])
        ).to(device)

    with torch.inference_mode():
        output_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    response_ids = output_ids[0, input_ids.shape[-1]:].tolist()
    return tokenizer.decode(response_ids, skip_special_tokens=True).strip()


def generate_group(model, tokenizer, task, language, split, count, batch_size,
                   max_retries, seed, call_number, device, stats,
                   avoid_prompts=()):
    accepted = []
    max_calls = math.ceil(count / batch_size) + max_retries
    attempts = 0

    while len(accepted) < count and attempts < max_calls:
        needed = min(batch_size, count - len(accepted))
        request = make_generation_request(
            task, language, split, needed, retry=attempts > 0,
            avoid_prompts=list(avoid_prompts) + accepted,
        )
        set_seed(seed + call_number[0])
        call_number[0] += 1
        attempts += 1
        stats["generation_calls"] += 1
        response = generate_batch(
            model, tokenizer, request, device,
            max_new_tokens=max(256, needed * 80),
            temperature=0.85,
            top_p=0.92,
        )
        candidates = parse_prompts(response)
        if candidates is None:
            stats["invalid_responses"] += 1
            continue

        for candidate in candidates:
            if len(accepted) >= count:
                stats["invalid_candidates"] += 1
                continue
            if not isinstance(candidate, str) or not candidate.strip():
                stats["invalid_candidates"] += 1
                continue
            instruction = candidate.strip()
            normalized = normalize_instruction(instruction)
            if normalized in stats["seen"]:
                stats["duplicates"] += 1
                continue
            stats["seen"].add(normalized)
            accepted.append(instruction)

    if len(accepted) < count:
        stats["shortfalls"].append(
            {"split": split, "task": task, "language": language,
             "requested": count, "generated": len(accepted)}
        )
    return accepted


def validate_prompt_bank(prompt_bank, train_languages, evaluation_languages,
                         train_count, evaluation_count):
    expected_tasks = list(QUESTIONS)
    if list(prompt_bank) != ["train", "evaluation"]:
        raise ValueError("Prompt bank has unexpected split keys")
    if list(prompt_bank["train"]) != expected_tasks:
        raise ValueError("Training prompt bank has unexpected tasks")
    if list(prompt_bank["evaluation"]) != expected_tasks:
        raise ValueError("Evaluation prompt bank has unexpected tasks")

    seen = set()
    for split, languages, count in (
        ("train", train_languages, train_count),
        ("evaluation", evaluation_languages, evaluation_count),
    ):
        split_prompts = prompt_bank[split]
        for task in expected_tasks:
            if list(split_prompts[task]) != list(languages):
                raise ValueError(f"Unexpected {split} language keys for {task}")
            for language in languages:
                prompts = split_prompts[task][language]
                if not isinstance(prompts, list) or len(prompts) > count:
                    raise ValueError(f"Invalid prompt list for {split}/{task}/{language}")
                for instruction in prompts:
                    if not isinstance(instruction, str) or not instruction.strip():
                        raise ValueError(f"Empty prompt in {split}/{task}/{language}")
                    normalized = normalize_instruction(instruction)
                    if normalized in seen:
                        raise ValueError(f"Duplicate prompt in {split}/{task}/{language}")
                    seen.add(normalized)
    if any(language in prompt_bank["train"][task]
           for task in expected_tasks for language in ("it", "vi")):
        raise ValueError("Italian and Vietnamese must not be present in training")


def print_summary(prompt_bank, stats, train_languages, evaluation_languages,
                  train_count, evaluation_count):
    total_train = 0
    total_evaluation = 0
    for split, languages, target in (
        ("train", train_languages, train_count),
        ("evaluation", evaluation_languages, evaluation_count),
    ):
        print(f"\n{split.title()} prompt counts (target {target} per task/language):")
        for task in QUESTIONS:
            counts = []
            for language in languages:
                count = len(prompt_bank[split][task][language])
                counts.append(f"{language}={count}")
                if split == "train":
                    total_train += count
                else:
                    total_evaluation += count
            print(f"  {task}: " + ", ".join(counts))
    print(f"\nTotal training prompts: {total_train}")
    print(f"Total evaluation prompts: {total_evaluation}")
    print(f"Total prompts: {total_train + total_evaluation}")
    print(f"Discarded duplicate candidates: {stats['duplicates']}")
    print(f"Discarded invalid candidates: {stats['invalid_candidates']}")
    print(f"Invalid JSON/schema responses: {stats['invalid_responses']}")
    print(f"Generation calls: {stats['generation_calls']}")
    print(f"Generation shortfalls: {len(stats['shortfalls'])}")
    for shortfall in stats["shortfalls"]:
        print("  " + json.dumps(shortfall, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-languages", nargs="+", choices=TRAIN_LANGUAGES,
                        default=list(TRAIN_LANGUAGES))
    parser.add_argument("--evaluation-languages", nargs="+", choices=EVALUATION_LANGUAGES,
                        default=list(EVALUATION_LANGUAGES))
    parser.add_argument("--train-count", type=int, default=20)
    parser.add_argument("--evaluation-count", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=10,
                        help="Candidates requested per Qwen generation call")
    parser.add_argument("--max-retries", type=int, default=3,
                        help="Additional calls per task/language to fill missing candidates")
    parser.add_argument("--seed", type=int, default=20261225)
    parser.add_argument("--model", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--revision", default="c202236235762e1c871ad0ccb60c8ee5ba337b9a")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=Path("prompt_bank.json"))
    args = parser.parse_args()

    if args.train_count < 0 or args.evaluation_count < 0:
        parser.error("prompt counts must be non-negative")
    if args.batch_size < 1 or args.max_retries < 0:
        parser.error("batch size must be positive and retries non-negative")
    if len(set(args.train_languages)) != len(args.train_languages):
        parser.error("training languages must be unique")
    if len(set(args.evaluation_languages)) != len(args.evaluation_languages):
        parser.error("evaluation languages must be unique")

    model, tokenizer = load_llm(
        args.model, revision=args.revision, device=args.device, loader="causal"
    )
    stats = {
        "seen": set(),
        "duplicates": 0,
        "invalid_candidates": 0,
        "invalid_responses": 0,
        "generation_calls": 0,
        "shortfalls": [],
    }
    call_number = [0]
    prompt_bank = {"train": {}, "evaluation": {}}

    for task in QUESTIONS:
        prompt_bank["train"][task] = {}
        for language in args.train_languages:
            prompt_bank["train"][task][language] = generate_group(
                model, tokenizer, task, language, "train", args.train_count,
                args.batch_size, args.max_retries, args.seed, call_number,
                args.device, stats,
            )
            print(f"train {task}/{language}: {len(prompt_bank['train'][task][language])}", flush=True)

    for task in QUESTIONS:
        prompt_bank["evaluation"][task] = {}
        for language in args.evaluation_languages:
            prompt_bank["evaluation"][task][language] = generate_group(
                model, tokenizer, task, language, "evaluation", args.evaluation_count,
                args.batch_size, args.max_retries, args.seed, call_number,
                args.device, stats,
                avoid_prompts=prompt_bank["train"].get(task, {}).get(language, []),
            )
            print(
                f"evaluation {task}/{language}: "
                f"{len(prompt_bank['evaluation'][task][language])}",
                flush=True,
            )

    validate_prompt_bank(
        prompt_bank, args.train_languages, args.evaluation_languages,
        args.train_count, args.evaluation_count,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(prompt_bank, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print_summary(
        prompt_bank, stats, args.train_languages, args.evaluation_languages,
        args.train_count, args.evaluation_count,
    )
    print(f"\nSaved prompt bank to {args.output}")


if __name__ == "__main__":
    main()
