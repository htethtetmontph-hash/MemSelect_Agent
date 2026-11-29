import copy
import math
from functools import lru_cache

import gradio as gr
import pandas as pd

import memselect_agent as model_code


STRATEGIES = [
    ("AI on its own", "none"),
    ("Shown every earlier solution", "unfiltered"),
    ("Shown only correct earlier solutions", "success"),
    ("Utility-ranked earlier solutions", "utility"),
]
BATCH_SIZE = 8
MAX_NEW_TOKENS = 320


@lru_cache(maxsize=1)
def load_agent():
    missing = [
        name
        for name, module in (
            ("torch", model_code.torch),
            ("datasets", model_code.load_dataset),
            ("sentence-transformers", model_code.SentenceTransformer),
            ("transformers", model_code.AutoModelForCausalLM),
        )
        if module is None
    ]
    if missing:
        raise gr.Error(
            "Missing packages: "
            + ", ".join(missing)
            + ". Install them with pip, then restart the app."
        )

    device = "cuda" if model_code.torch.cuda.is_available() else "cpu"
    return (
        model_code.MemSelectAgent(
            model_code.DEFAULT_LLM_NAME,
            model_code.DEFAULT_EMBEDDING_MODEL,
            device,
        ),
        device,
    )


def prepare_comparison(warmup_count, top_k, progress=gr.Progress()):
    agent, device = load_agent()
    stream, _ = model_code.load_data(warmup_count, 1)
    memories = {}

    for strategy_index, (label, strategy) in enumerate(STRATEGIES):
        memory = model_code.EpisodicMemory(
            strategy,
            config=dict(model_code.MEMORY_CONFIG),
        )
        if strategy != "none":
            for start in range(0, len(stream), BATCH_SIZE):
                batch = stream[start : start + BATCH_SIZE]
                agent.solve_batch(
                    batch,
                    memory,
                    top_k=top_k,
                    max_new_tokens=MAX_NEW_TOKENS,
                )
                progress(
                    (strategy_index + (start + len(batch)) / len(stream))
                    / len(STRATEGIES),
                    desc=f"Preparing {label}",
                )
        else:
            progress(
                (strategy_index + 1) / len(STRATEGIES),
                desc=f"Preparing {label}",
            )
        memories[strategy] = memory

    return (
        memories,
        [],
        f"Ready on {device}. Enter a question to compare all four approaches.\n\n"
        "**Evaluation note:** live answers are for demonstration only and are not added "
        "to the prepared memory.",
    )


def score_question(question, expected_answer, memories, history, top_k, progress=gr.Progress()):
    question = question.strip()
    answer_text = expected_answer.strip().replace(",", "")
    if not question:
        raise gr.Error("Enter a math question first.")
    if not answer_text:
        raise gr.Error("Enter the correct numeric answer so the results can be scored.")
    try:
        gold_answer = float(answer_text)
    except ValueError as error:
        raise gr.Error("The correct answer must be a number.") from error
    if not math.isfinite(gold_answer):
        raise gr.Error("Enter a finite numeric answer.")
    if not memories:
        raise gr.Error("Click Prepare comparison before submitting questions.")

    agent, _ = load_agent()
    # Use a disposable copy so an interactive answer never changes the prepared baseline.
    candidate_memories = copy.deepcopy(memories)
    question_embedding = agent.embed([question])[0]
    retrieval_rows = []
    results = {}
    for index, (label, strategy) in enumerate(STRATEGIES):
        memory = candidate_memories[strategy]
        retrieved = memory.retrieve(question_embedding, k=top_k)
        if not retrieved:
            retrieval_rows.append(
                {
                    "Approach": label,
                    "Rank": "-",
                    "Cosine similarity": "-",
                    "Ranking score": "-",
                    "Utility": "-",
                    "Stored outcome": "No memory",
                    "Retrieved previous question": "No previous experience retrieved.",
                    "Stored solution preview": "-",
                }
            )
        for rank, (memory_index, similarity) in enumerate(retrieved, 1):
            item = memory.items[memory_index]
            utility = min(max(float(item["utility"]), 0.0), 1.0)
            ranking_score = (
                similarity * (0.5 + 0.5 * utility)
                if strategy == "utility"
                else similarity
            )
            reasoning = item["reasoning"]
            if len(reasoning) > 500:
                reasoning = reasoning[:500] + "..."
            retrieval_rows.append(
                {
                    "Approach": label,
                    "Rank": rank,
                    "Cosine similarity": f"{similarity:.3f}",
                    "Ranking score": f"{ranking_score:.3f}",
                    "Utility": f"{utility:.3f}" if strategy == "utility" else "N/A",
                    "Stored outcome": "Correct" if item["correct"] else "Incorrect",
                    "Retrieved previous question": item["problem"],
                    "Stored solution preview": reasoning,
                }
            )

        solved = agent.solve_batch(
            [{"q": question, "a": gold_answer}],
            memory,
            top_k=top_k,
            max_new_tokens=MAX_NEW_TOKENS,
        )[0]
        results[strategy] = {
            "answer": model_code.parse_answer(solved["reasoning"]),
            "correct": solved["correct"],
            "reasoning": solved["reasoning"],
        }
        progress((index + 1) / len(STRATEGIES), desc=f"Solving with {label}")

    updated_history = list(history or [])
    updated_history.append(
        {
            "question": question,
            "expected_answer": gold_answer,
            "results": results,
        }
    )

    latest_rows = []
    explanation_sections = []
    for label, strategy in STRATEGIES:
        result = results[strategy]
        answer = result["answer"]
        latest_rows.append(
            {
                "Approach": label,
                "AI answer": f"{answer:g}" if answer is not None else "No numeric answer found",
                "Outcome": "Correct" if result["correct"] else f"Incorrect (answer: {gold_answer:g})",
            }
        )
        explanation_sections.append(
            f"### {label}\n\n{result['reasoning'] or 'No explanation returned.'}"
        )

    summary_rows = []
    for label, strategy in STRATEGIES:
        correct_count = sum(
            record["results"][strategy]["correct"] for record in updated_history
        )
        total = len(updated_history)
        summary_rows.append(
            {
                "Approach": label,
                "Correct answers": f"{correct_count}/{total}",
                "Accuracy": f"{correct_count / total:.1%}",
                "Memory entries retained": len(memories[strategy].items),
            }
        )

    return (
        memories,
        updated_history,
        pd.DataFrame(retrieval_rows),
        pd.DataFrame(latest_rows),
        pd.DataFrame(summary_rows),
        "\n\n---\n\n".join(explanation_sections),
    )


with gr.Blocks(title="Live Math Comparison") as demo:
    gr.Markdown(
        "# Compare how the AI solves math questions\n"
        "Prepare the approaches once, then enter a math question and its correct "
        "numeric answer. The same question is tested with all four approaches.\n\n"
        "**Utility ranking** combines novelty and estimated usefulness; it does not "
        "guarantee that every retrieved example is correct. "
        "**Live results are illustrative, not a formal GSM8K evaluation.**"
    )

    memories_state = gr.State(None)
    history_state = gr.State([])

    with gr.Row():
        warmup_count = gr.Slider(
            minimum=4,
            maximum=32,
            value=4,
            step=4,
            label="Earlier practice questions",
            info="Used to prepare the approaches that show earlier solutions.",
        )
        top_k = gr.Slider(
            minimum=1,
            maximum=5,
            value=3,
            step=1,
            label="Earlier solutions shown",
        )
    prepare_button = gr.Button("Prepare comparison", variant="secondary")
    status_output = gr.Markdown("The first preparation may take a few minutes.")

    question_input = gr.Textbox(
        label="Math question",
        placeholder="For example: A bakery starts with 48 muffins...",
        lines=4,
    )
    answer_input = gr.Textbox(
        label="Correct numeric answer",
        placeholder="For example: 36",
    )
    compare_button = gr.Button("Compare all four approaches", variant="primary")

    retrieval_output = gr.Dataframe(
        label="Previous examples retrieved before solving",
        headers=[
            "Approach",
            "Rank",
            "Cosine similarity",
            "Ranking score",
            "Utility",
            "Stored outcome",
            "Retrieved previous question",
            "Stored solution preview",
        ],
        interactive=False,
        wrap=True,
    )
    gr.Markdown(
        "Each row is one retrieved memory. Rank shows the order used in the prompt; "
        "cosine similarity measures question similarity; ranking score shows the "
        "value used to order memories (utility-adjusted for the utility strategy). "
        "The stored question and solution preview show the actual context supplied "
        "to the model."
    )
    latest_output = gr.Dataframe(
        label="Answers to the latest question",
        headers=["Approach", "AI answer", "Outcome"],
        interactive=False,
    )
    summary_output = gr.Dataframe(
        label="Results so far in this session",
        headers=["Approach", "Correct answers", "Accuracy", "Memory entries retained"],
        interactive=False,
    )
    explanation_output = gr.Markdown()

    prepare_button.click(
        prepare_comparison,
        inputs=[warmup_count, top_k],
        outputs=[memories_state, history_state, status_output],
    )
    compare_button.click(
        score_question,
        inputs=[
            question_input,
            answer_input,
            memories_state,
            history_state,
            top_k,
        ],
        outputs=[
            memories_state,
            history_state,
            retrieval_output,
            latest_output,
            summary_output,
            explanation_output,
        ],
    )


if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1).launch(share=True)
