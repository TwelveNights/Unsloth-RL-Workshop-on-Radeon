Provides a Jupyter Notebook that runs on AMD Radeon machines to fine-tune a model to play Sudoku using GRPO and unsloth.
The attached presentation explains the why and how of fine-tuning. The notebook contains code for Sudoku too.
The learning parameters are tuned for a 48 GB AMD Radeon PRO W7900 (`num_generations=8`, `num_iterations=2`, `lora_rank=16`, `max_completion_length=576`, `max_steps=12`, ~15 GB peak VRAM) so the training cell completes in about 5 to 6 minutes (about 10 minutes end to end), fitting comfortably inside a workshop session.

The notebook keeps the RL-specific parts in view (a toy GRPO loop that runs on the CPU, the prompt,
the reward functions, the trainer) and imports the rest from two files next to it, so run it from a
clone of this repository:

| File | Contents |
|---|---|
| `sudoku_env.py` | The Sudoku game, sandboxed 3-puzzle training suite, fixed 10-puzzle benchmark, and naive greedy baseline |
| `workshop_utils.py` | Loading Gemma 4 with LoRA, generation, the prompt dataset, saving and export |

## Bonus: SFT notebook

`Gemma4_(E2B)_SFT_Sudoku_Board_Parsing.ipynb` is a short (about 10 minute) extra for
people who finish early. It starts with a toy SFT loop on the CPU (the same toy model as the
main notebook's GRPO loop, trained on a label instead of a reward), then fine-tunes the same Gemma 4 E2B with supervised fine-tuning
to turn an 81-character Sudoku string into the `board` list the GRPO notebook uses, and
scores the model on held-out puzzles before and after. Its dataset is in `data/`
(1,000 train and 50 test examples, under 1 MB); `python data/make_sudoku_sft.py`
regenerates it.

## Slides

The deck for the talk is 24 slides on the AMD corporate template, with Wi-Fi, notebook
access, and Developer Program prerequisite slides up front, two section dividers ("Part 1: The Concepts" and "Part 2:
Hands-On") separating the theory from the hands-on walkthrough, and full-bleed AMD
background imagery. It ends with two AI DevDay World Tour event slides: the Jenga
swag giveaway and the session feedback survey (QR code).

| File | Use |
|---|---|
| `docs/AMD-Unsloth-GRPO-Fine-tuning1.pdf` | Presenting. Renders identically everywhere, with no dependency on PowerPoint or on the AMD corporate fonts. |
| `docs/AMD-Unsloth-GRPO-Fine-tuning1.pptx` | Editing. The source the PDF is exported from. |

If you edit the `.pptx`, re-export the PDF in the same commit so the two stay in sync.
