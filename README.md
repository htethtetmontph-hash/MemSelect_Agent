# MemSelect Agent

MemSelect Agent explores how an AI math solver can manage long-term memory. Instead of keeping every past solution, it selects useful experiences and retrieves relevant ones when solving new problems.

The project evaluates memory strategies on GSM8K math problems using a language model and sentence embeddings.

## Memory strategies

- **No memory** — solves without past examples.
- **Unfiltered memory** — can retrieve any earlier solution.
- **Successful memory** — retrieves only earlier solutions that were correct.
- **Utility-ranked memory** — selects and ranks memories based on their usefulness.

## Repository contents

- `memselect_agent.py` — agent, memory strategies, and evaluation.
- `live_demo_gradio.py` — interactive comparison demo.
- `ablation_study.py` — ablation experiments.

## Requirements

Python 3.10 or newer is recommended. Install the dependencies:

```bash
pip install numpy pandas torch datasets sentence-transformers transformers

The project uses the [GSM8K dataset](https://huggingface.co/datasets/openai/gsm8k), loaded automatically from Hugging Face when you run the code.
