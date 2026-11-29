import argparse
import itertools
import json
import math
import time
from pathlib import Path

import memselect_agent as core


BASE_CONFIG = dict(core.MEMORY_CONFIG)


ABLATIONS = {
    "utility": dict(BASE_CONFIG),
    "E1_novelty_only": dict(
        BASE_CONFIG,
        W_NOVELTY=0.6,
        W_SUCCESS=0.0,
    ),
    "E2_correctness_only": dict(
        BASE_CONFIG,
        W_NOVELTY=0.0,
        W_SUCCESS=0.4,
        COMMIT_TAU=0.4,
    ),
    "E3_no_decay_no_pruning": dict(
        BASE_CONFIG,
        U_DECAY=1.0,
        REMOVE_TAU=-1.0,
        MIN_USES=10**9,
    ),
    "E4_low_loss": dict(BASE_CONFIG, U_LOSS=0.10),
    "E4_medium_loss": dict(BASE_CONFIG, U_LOSS=0.15),
    "E4_high_loss": dict(BASE_CONFIG, U_LOSS=0.30),
}


def load_seeded_data(stream_size, eval_size, seed):
    dataset = core.load_dataset("openai/gsm8k", "main")

    def parse_gold(answer):
        return float(answer.split("####")[-1].strip().replace(",", ""))

    stream = dataset["train"].shuffle(seed=seed).select(range(stream_size))
    eval_set = dataset["test"].shuffle(seed=seed).select(range(eval_size))
    stream = [{"q": row["question"], "a": parse_gold(row["answer"])} for row in stream]
    eval_set = [{"q": row["question"], "a": parse_gold(row["answer"])} for row in eval_set]
    return stream, eval_set


def exact_mcnemar(rows_a, rows_b):
    """Exact two-sided McNemar test on paired binary outcomes."""
    both_correct = a_only = b_only = both_wrong = 0
    for a, b in zip(rows_a, rows_b):
        if a and b:
            both_correct += 1
        elif a:
            a_only += 1
        elif b:
            b_only += 1
        else:
            both_wrong += 1

    n = a_only + b_only
    if n == 0:
        p_value = 1.0
    else:
        smaller = min(a_only, b_only)
        p_value = 2.0 * sum(
            math.comb(n, i) / (2.0 ** n)
            for i in range(smaller + 1)
        )
        p_value = min(p_value, 1.0)

    return {
        "both_correct": both_correct,
        "a_only": a_only,
        "b_only": b_only,
        "both_wrong": both_wrong,
        "p_value": p_value,
    }


def evaluate_timed(agent, eval_set, memory, top_k, batch_size, max_new_tokens):
    rows = []
    prompt_chars = []
    prompt_tokens = []
    latencies = []

    for start in range(0, len(eval_set), batch_size):
        batch = eval_set[start:start + batch_size]
        embeddings = agent.embed([item["q"] for item in batch])
        retrieved = [memory.retrieve(embedding, k=top_k) for embedding in embeddings]
        messages = [
            core.build_messages(
                item["q"],
                [memory.items[index] for index, _ in item_retrieval],
            )
            for item, item_retrieval in zip(batch, retrieved)
        ]

        prompt_chars.extend(sum(len(message["content"]) for message in messages_per_problem) for messages_per_problem in messages)
        prompt_tokens.extend(
            len(agent.tokenizer.apply_chat_template(message, tokenize=True, add_generation_prompt=True))
            for message in messages
        )

        started = time.perf_counter()
        texts = agent.generate(messages, max_new_tokens=max_new_tokens)
        latencies.append((time.perf_counter() - started) * 1000.0)

        for problem, item_retrieval, text in zip(batch, retrieved, texts):
            pred = core.parse_answer(text)
            correct = core.is_correct(pred, problem["a"])
            used = [memory.items[index] for index, _ in item_retrieval]
            rows.append({
                "correct": int(correct),
                "mean_sim": core.np.mean([sim for _, sim in item_retrieval]) if item_retrieval else core.np.nan,
                "retr_precision": core.np.mean([item["correct"] for item in used]) if used else core.np.nan,
                "retr_hit_rate": core.np.mean(
                    [item["hits"] / item["uses"] for item in used if item["uses"] > 0]
                ) if any(item["uses"] > 0 for item in used) else core.np.nan,
            })

    df = core.pd.DataFrame(rows)
    outcomes = df["correct"].to_numpy()
    boots = [
        core.np.random.choice(outcomes, len(outcomes)).mean()
        for _ in range(1000)
    ]

    summary = {
        "accuracy": float(outcomes.mean() * 100),
        "ci_low": float(core.np.percentile(boots, 2.5) * 100),
        "ci_high": float(core.np.percentile(boots, 97.5) * 100),
        "mem_items": len(memory.items),
        "mem_kb": round(memory.footprint_kb(), 1),
        "committed": memory.stats["committed"],
        "removed": memory.stats["removed"],
        "retrieval_sim": float(df["mean_sim"].mean()),
        "retrieval_precision": float(df["retr_precision"].mean()),
        "memory_hit_rate": float(df["retr_hit_rate"].mean()),
        "mean_prompt_chars": float(core.np.mean(prompt_chars)),
        "mean_prompt_tokens": float(core.np.mean(prompt_tokens)),
        "mean_batch_latency_ms": float(core.np.mean(latencies)),
    }
    return summary, df


def run_one(agent, stream, eval_set, seed, experiment, strategy, config,
            top_k, batch_size, max_new_tokens, capacity=None):
    core.set_seed(seed)
    memory = core.EpisodicMemory(
        strategy,
        capacity=capacity,
        config=config,
    )
    core.run_stream(
        agent,
        stream,
        memory,
        batch_size=batch_size,
        top_k=top_k,
        max_new_tokens=max_new_tokens,
    )
    summary, df = evaluate_timed(
        agent,
        eval_set,
        memory,
        top_k,
        batch_size,
        max_new_tokens,
    )
    summary.update({
        "experiment": experiment,
        "seed": seed,
        "strategy": strategy,
        "top_k": top_k,
        "capacity": capacity,
    })
    return summary, df


def main():
    parser = argparse.ArgumentParser(
        description="MemSelect-Agent ablation and robustness study"
    )
    parser.add_argument("--stream-size", type=int, default=200)
    parser.add_argument("--eval-size", type=int, default=200)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=320)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--save-dir", default="ablation_results")
    parser.add_argument("--llm-name", default=core.DEFAULT_LLM_NAME)
    parser.add_argument("--embedding-model", default=core.DEFAULT_EMBEDDING_MODEL)
    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=["E1", "E2", "E3", "E4", "E5", "E6", "all"],
        default=["all"],
    )
    args = parser.parse_args()

    missing = [
        name
        for name, module in {
            "numpy": core.np,
            "pandas": core.pd,
            "torch": core.torch,
            "datasets": core.load_dataset,
            "sentence-transformers": core.SentenceTransformer,
            "transformers": core.AutoModelForCausalLM,
        }.items()
        if module is None
    ]
    if missing:
        raise SystemExit("Missing dependencies: " + ", ".join(missing))

    experiments = set(args.experiments)
    if "all" in experiments:
        experiments = {"E1", "E2", "E3", "E4", "E5", "E6"}

    device = "cuda" if core.torch.cuda.is_available() else "cpu"
    agent = core.MemSelectAgent(args.llm_name, args.embedding_model, device)
    output_dir = Path(args.save_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_summaries = []
    paired_results = {}

    for seed in args.seeds:
        stream, eval_set = load_seeded_data(
            args.stream_size,
            args.eval_size,
            seed,
        )

        # Baseline for seed-dependent paired comparisons.
        baseline_runs = {}
        for strategy in ("none", "unfiltered", "success", "utility"):
            summary, df = run_one(
                agent,
                stream,
                eval_set,
                seed,
                "baseline",
                strategy,
                BASE_CONFIG,
                args.top_k,
                args.batch_size,
                args.max_new_tokens,
            )
            all_summaries.append(summary)
            baseline_runs[strategy] = df
            df.to_csv(
                output_dir / f"baseline_{strategy}_seed{seed}.csv",
                index=False,
            )

        for comparison in ("unfiltered", "success", "none"):
            paired_results[(seed, comparison)] = exact_mcnemar(
                baseline_runs["utility"]["correct"].tolist(),
                baseline_runs[comparison]["correct"].tolist(),
            )

        if "E1" in experiments:
            summary, df = run_one(
                agent, stream, eval_set, seed, "E1_novelty_only",
                "utility", ABLATIONS["E1_novelty_only"],
                args.top_k, args.batch_size, args.max_new_tokens,
            )
            all_summaries.append(summary)
            df.to_csv(output_dir / f"E1_seed{seed}.csv", index=False)

        if "E2" in experiments:
            summary, df = run_one(
                agent, stream, eval_set, seed, "E2_correctness_only",
                "utility", ABLATIONS["E2_correctness_only"],
                args.top_k, args.batch_size, args.max_new_tokens,
            )
            all_summaries.append(summary)
            df.to_csv(output_dir / f"E2_seed{seed}.csv", index=False)

        if "E3" in experiments:
            summary, df = run_one(
                agent, stream, eval_set, seed, "E3_no_decay_no_pruning",
                "utility", ABLATIONS["E3_no_decay_no_pruning"],
                args.top_k, args.batch_size, args.max_new_tokens,
            )
            all_summaries.append(summary)
            df.to_csv(output_dir / f"E3_seed{seed}.csv", index=False)

        if "E4" in experiments:
            for name in ("E4_low_loss", "E4_medium_loss", "E4_high_loss"):
                summary, df = run_one(
                    agent, stream, eval_set, seed, name,
                    "utility", ABLATIONS[name],
                    args.top_k, args.batch_size, args.max_new_tokens,
                )
                all_summaries.append(summary)
                df.to_csv(output_dir / f"{name}_seed{seed}.csv", index=False)

        if "E5" in experiments:
            utility_summary, _ = run_one(
                agent, stream, eval_set, seed, "E5_capacity_reference",
                "utility", BASE_CONFIG,
                args.top_k, args.batch_size, args.max_new_tokens,
            )
            all_summaries.append(utility_summary)
            capacity = utility_summary["mem_items"]

            for strategy in ("unfiltered", "success"):
                summary, df = run_one(
                    agent, stream, eval_set, seed,
                    f"E5_{strategy}_capacity_{capacity}",
                    strategy, BASE_CONFIG,
                    args.top_k, args.batch_size, args.max_new_tokens,
                    capacity=capacity,
                )
                all_summaries.append(summary)
                df.to_csv(
                    output_dir / f"E5_{strategy}_capacity_seed{seed}.csv",
                    index=False,
                )

        if "E6" in experiments:
            for top_k in (1, 3, 5):
                summary, df = run_one(
                    agent, stream, eval_set, seed, f"E6_topk_{top_k}",
                    "utility", BASE_CONFIG,
                    top_k, args.batch_size, args.max_new_tokens,
                )
                all_summaries.append(summary)
                df.to_csv(
                    output_dir / f"E6_topk_{top_k}_seed{seed}.csv",
                    index=False,
                )

    summary_df = core.pd.DataFrame(all_summaries)
    summary_df.to_csv(output_dir / "ablation_summary.csv", index=False)
    with open(output_dir / "ablation_summary.json", "w", encoding="utf-8") as file:
        json.dump(all_summaries, file, indent=2)
    with open(output_dir / "mcnemar_results.json", "w", encoding="utf-8") as file:
        json.dump(
            {
                f"{seed}_{comparison}": result
                for (seed, comparison), result in paired_results.items()
            },
            file,
            indent=2,
        )

    print("\nAblation summary:")
    print(summary_df.round(3).to_string(index=False))
    print(f"\nSaved results to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
