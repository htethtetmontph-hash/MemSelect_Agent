import argparse
import json
import random
import re
from pathlib import Path

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

try:
    import pandas as pd
except ImportError:  # pragma: no cover
    pd = None

try:
    import torch
except ImportError:  # pragma: no cover - runtime dependency is installed by the user when needed.
    torch = None

try:
    from datasets import load_dataset
except ImportError:  # pragma: no cover
    load_dataset = None

try:
    from sentence_transformers import SentenceTransformer
except ImportError:  # pragma: no cover
    SentenceTransformer = None

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
except ImportError:  # pragma: no cover
    AutoModelForCausalLM = None
    AutoTokenizer = None


SEED = 42
DEFAULT_LLM_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MEMORY_CONFIG = {
    "COMMIT_TAU": 0.50,
    "W_NOVELTY": 0.6,
    "W_SUCCESS": 0.4,
    "U_GAIN": 0.15,
    "U_LOSS": 0.10,
    "U_DECAY": 0.98,
    "REMOVE_TAU": 0.25,
    "MIN_USES": 3,
}

def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    if np is not None:
        np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)


SYSTEM_PROMPT = (
    "You are a careful math tutor. Solve the problem step by step, then finish with "
    "a last line exactly of the form 'Final answer: <number>'."
)


def parse_answer(text: str):
    match = re.search(r"Final answer:\s*\$?\s*(-?[\d,]*\.?\d+)", text, re.I)
    if match is not None:
        s = match.group(1)
    else:
        nums = re.findall(r"-?[\d,]*\.?\d+", text)
        if not nums:
            return None
        s = nums[-1]

    try:
        return float(s.replace(",", ""))
    except ValueError:
        return None


def is_correct(pred, gold_ans):
    return pred is not None and abs(pred - gold_ans) < 1e-4


def build_messages(problem: str, memories):
    if not memories:
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": problem},
        ]

    context = "Here are previously attempted problems. Use them only if they are relevant.\n\n"
    for idx, memory in enumerate(memories, 1):
        tag = "CORRECT" if memory["correct"] else "INCORRECT - do not copy this reasoning"
        context += (
            f"### Past experience {idx} [{tag}]\n"
            f"Problem: {memory['problem']}\n"
            f"Solution: {memory['reasoning']}\n\n"
        )
    context += "### New problem\n"

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": context + problem},
    ]


class EpisodicMemory:
    """Strategy: none | unfiltered | success | utility."""

    def __init__(self, strategy, capacity=None, config=None):
        self.strategy = strategy
        self.capacity = capacity
        self.config = config or {}
        self.items = []
        self.t = 0
        self.stats = {"seen": 0, "committed": 0, "removed": 0}

    def retrieve(self, q_emb, k=3):
        if self.strategy == "none" or not self.items:
            return []

        emb_matrix = np.stack([memory["emb"] for memory in self.items])
        sims = emb_matrix @ q_emb
        score = sims.copy()

        if self.strategy == "utility":
            utility = np.clip([memory["utility"] for memory in self.items], 0, 1)
            score = sims * (0.5 + 0.5 * utility)

        idx = np.argsort(-score)[:k]
        return [(int(i), float(sims[i])) for i in idx]

    def commit(self, exp):
        self.stats["seen"] += 1
        strategy = self.strategy

        if strategy == "none":
            return
        if strategy == "success" and not exp["correct"]:
            return
        if strategy == "utility":
            novelty = 1.0
            if self.items:
                existing = np.stack([memory["emb"] for memory in self.items])
                novelty = 1.0 - float(np.max(existing @ exp["emb"]))
            exp["utility"] = (
                self.config.get("W_NOVELTY", 0.6) * novelty
                + self.config.get("W_SUCCESS", 0.4) * (1.0 if exp["correct"] else 0.0)
            )
            if exp["utility"] < self.config.get("COMMIT_TAU", 0.5):
                return
        else:
            exp["utility"] = 0.5

        self.t += 1
        exp["born"] = self.t
        self.items.append(exp)
        self.stats["committed"] += 1
        self._enforce_capacity()

    def _enforce_capacity(self):
        while self.capacity and len(self.items) > self.capacity:
            if self.strategy == "utility":
                j = int(np.argmin([memory["utility"] for memory in self.items]))
            else:
                j = int(np.argmin([memory["born"] for memory in self.items]))
            self.items.pop(j)
            self.stats["removed"] += 1

    def feedback(self, retrieved, solved):
        for idx, _ in retrieved:
            memory = self.items[idx]
            memory["uses"] += 1
            if solved:
                memory["hits"] += 1
            if self.strategy == "utility":
                memory["utility"] += self.config.get("U_GAIN", 0.15) if solved else -self.config.get("U_LOSS", 0.10)

    def reconsider(self):
        if self.strategy != "utility":
            return

        for memory in self.items:
            memory["utility"] *= self.config.get("U_DECAY", 0.98)

        keep = [
            memory
            for memory in self.items
            if not (memory["uses"] >= self.config.get("MIN_USES", 3) and memory["utility"] < self.config.get("REMOVE_TAU", 0.25))
        ]
        self.stats["removed"] += len(self.items) - len(keep)
        self.items = keep

    def footprint_kb(self):
        return sum(
            memory["emb"].nbytes + len((memory["problem"] + memory["reasoning"]).encode())
            for memory in self.items
        ) / 1024


def make_exp(problem: str, text: str, correct: bool, emb):
    return {
        "problem": problem,
        "reasoning": text.strip()[:1200],
        "correct": bool(correct),
        "emb": emb,
        "utility": 0.5,
        "uses": 0,
        "hits": 0,
        "born": 0,
    }


def load_data(stream_size: int, eval_size: int):
    dataset = load_dataset("openai/gsm8k", "main")

    def parse_gold(answer):
        return float(answer.split("####")[-1].strip().replace(",", ""))

    stream = dataset["train"].shuffle(seed=SEED).select(range(stream_size))
    eval_set = dataset["test"].shuffle(seed=SEED).select(range(eval_size))

    stream = [{"q": row["question"], "a": parse_gold(row["answer"])} for row in stream]
    eval_set = [{"q": row["question"], "a": parse_gold(row["answer"])} for row in eval_set]
    return stream, eval_set


class MemSelectAgent:
    def __init__(self, llm_name: str, embedding_model: str, device: str):
        self.tokenizer = AutoTokenizer.from_pretrained(llm_name, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(
            llm_name,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        ).to(device).eval()
        self.embedder = SentenceTransformer(embedding_model, device=device)
        self.device = device

    def embed(self, texts):
        return self.embedder.encode(texts, normalize_embeddings=True, convert_to_numpy=True)

    def generate(self, messages_list, max_new_tokens: int = 320):
        prompts = [
            self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            for messages in messages_list
        ]
        encoded = self.tokenizer(prompts, return_tensors="pt", padding=True).to(self.device)
        generated = self.model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        generated_tokens = generated[:, encoded.input_ids.shape[1] :]
        texts = self.tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)
        return texts

    def solve_batch(self, batch, memory, top_k: int, max_new_tokens: int = 320):
        embeddings = self.embed([item["q"] for item in batch])
        retrieved = [memory.retrieve(e, k=top_k) for e in embeddings]
        messages = [
            build_messages(item["q"], [memory.items[idx] for idx, _ in item_retrieval])
            for item, item_retrieval in zip(batch, retrieved)
        ]
        texts = self.generate(messages, max_new_tokens=max_new_tokens)

        results = []
        for item, q_emb, item_retrieval, text in zip(batch, embeddings, retrieved, texts):
            pred = parse_answer(text)
            ok = is_correct(pred, item["a"])
            memory.feedback(item_retrieval, ok)
            results.append(make_exp(item["q"], text, ok, q_emb))

        for exp in results:
            memory.commit(exp)
        memory.reconsider()
        return results


def run_stream(agent: MemSelectAgent, stream, memory, batch_size: int = 8, top_k: int = 3, max_new_tokens: int = 320):
    if memory.strategy == "none":
        return

    for start in range(0, len(stream), batch_size):
        batch = stream[start : start + batch_size]
        agent.solve_batch(batch, memory, top_k=top_k, max_new_tokens=max_new_tokens)
        print(f"\r[{memory.strategy}] stream {min(start + batch_size, len(stream))}/{len(stream)} | memory={len(memory.items)}", end="")
    print()


def evaluate(agent: MemSelectAgent, eval_set, memory, batch_size: int = 8, top_k: int = 3, max_new_tokens: int = 320):
    rows = []
    for start in range(0, len(eval_set), batch_size):
        batch = eval_set[start : start + batch_size]
        embeddings = agent.embed([item["q"] for item in batch])
        retrieved = [memory.retrieve(e, k=top_k) for e in embeddings]
        messages = [
            build_messages(item["q"], [memory.items[idx] for idx, _ in item_retrieval])
            for item, item_retrieval in zip(batch, retrieved)
        ]
        texts = agent.generate(messages, max_new_tokens=max_new_tokens)

        for problem, item_retrieval, text in zip(batch, retrieved, texts):
            pred = parse_answer(text)
            ok = is_correct(pred, problem["a"])
            used = [memory.items[idx] for idx, _ in item_retrieval]
            rows.append(
                {
                    "correct": int(ok),
                    "mean_sim": np.mean([sim for _, sim in item_retrieval]) if item_retrieval else np.nan,
                    "retr_precision": np.mean([m["correct"] for m in used]) if used else np.nan,
                    "retr_hit_rate": np.mean([m["hits"] / m["uses"] for m in used if m["uses"] > 0]) if any(m["uses"] > 0 for m in used) else np.nan,
                }
            )

    df = pd.DataFrame(rows)
    acc = df["correct"].to_numpy()
    boots = [np.random.choice(acc, len(acc)).mean() for _ in range(1000)]
    return {
        "strategy": memory.strategy,
        "accuracy": acc.mean() * 100,
        "ci_low": np.percentile(boots, 2.5) * 100,
        "ci_high": np.percentile(boots, 97.5) * 100,
        "mem_items": len(memory.items),
        "mem_kb": round(memory.footprint_kb(), 1),
        "committed": memory.stats["committed"],
        "removed": memory.stats["removed"],
        "retrieval_sim": df["mean_sim"].mean(),
        "retrieval_precision": df["retr_precision"].mean(),
        "memory_hit_rate": df["retr_hit_rate"].mean(),
    }, df


def main():
    parser = argparse.ArgumentParser(description="MemSelect-Agent: selective long-term memory for an LLM math solver.")
    parser.add_argument("--stream-size", type=int, default=200)
    parser.add_argument("--eval-size", type=int, default=200)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=320)
    parser.add_argument("--llm-name", type=str, default=DEFAULT_LLM_NAME)
    parser.add_argument("--embedding-model", type=str, default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--capacity", type=int, default=None)
    parser.add_argument("--strategy", choices=["none", "unfiltered", "success", "utility"], default="utility")
    parser.add_argument("--save-dir", type=str, default=".")
    args = parser.parse_args()

    missing = [
        name
        for name, mod in {
            "numpy": np,
            "pandas": pd,
            "torch": torch,
            "datasets": load_dataset,
            "sentence-transformers": SentenceTransformer,
            "transformers": AutoModelForCausalLM,
        }.items()
        if mod is None
    ]
    if missing:
        raise SystemExit(
            "Missing dependencies: " + ", ".join(missing) + ". Install them with: "
            "pip install numpy pandas torch datasets sentence-transformers transformers"
        )

    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    stream, eval_set = load_data(args.stream_size, args.eval_size)
    agent = MemSelectAgent(args.llm_name, args.embedding_model, device)

    memory = EpisodicMemory(args.strategy, capacity=args.capacity, config=MEMORY_CONFIG)

    run_stream(
        agent,
        stream,
        memory,
        batch_size=args.batch_size,
        top_k=args.top_k,
        max_new_tokens=args.max_new_tokens,
    )

    result, df = evaluate(
        agent,
        eval_set,
        memory,
        batch_size=args.batch_size,
        top_k=args.top_k,
        max_new_tokens=args.max_new_tokens,
    )
    print("\nEvaluation summary:")
    print(pd.DataFrame([result]).round(3).to_string(index=False))

    output_dir = Path(args.save_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_dir / "memselect_eval_results.csv", index=False)
    with open(output_dir / "memselect_summary.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
