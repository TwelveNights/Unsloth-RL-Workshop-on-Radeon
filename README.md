Provides a Jupyter Notebook (`Gemma4_(E4B)_Reinforcement_Learning_Sudoku_Game.ipynb`) that runs on AMD Radeon machines to fine-tune Gemma 4 E4B (`unsloth/gemma-4-E4B-it`) to play Sudoku using GRPO and Unsloth.
The attached presentation explains the why and how of fine-tuning. The notebook contains code for Sudoku too.
The learning parameters are tuned for a 48 GB AMD Radeon PRO W7900 (`num_generations=8`, `num_iterations=2`, `lora_rank=16` [~42.4M params, 0.53% of 8.0B], `max_completion_length=608`, `max_steps=10`, `warmup_steps=0`, 3-puzzle suite `(40, 45, 50)`, ~21 GB peak VRAM [19.7 GB allocated / 21.0 GB reserved]) so the training cell completes in about 9 minutes on a fresh cold pod (~7 minutes warm) and about 13 minutes end to end (~10½ minutes warm; ~16 minutes with the optional 2¾-minute `checkpoint-10 -> 14` resume cell). With zero prompt hints, GRPO lifts 10-puzzle benchmark reliability from `1/10` naive greedy and `3.9/10` untrained average (44% failures; `5.3/10` live 3-draw `[0, 8, 8]`) to `8/10` (`89.1%` moves: Easy `2/2`, Medium `4/4`, Hard `2/4`) on `5/5` draws at Step 10 (`8/8` draws including post-resume), with `0` failures and `KL = 0.0083`.

The notebook keeps the RL-specific parts in view (a toy GRPO loop that runs on the CPU, the prompt,
the reward functions, the trainer) and imports the rest from two files next to it, so run it from a
clone of this repository:

| File | Contents |
|---|---|
| `sudoku_env.py` | The Sudoku game, sandboxed 3-puzzle training suite `(40, 45, 50)`, fixed 10-puzzle benchmark (single and multi-attempt), and naive greedy baseline |
| `workshop_utils.py` | Loading Gemma 4 E4B with LoRA, single and parallel batched generation, the prompt dataset, saving and export |

## Bonus: SFT notebook

`Gemma4_(E2B)_SFT_Sudoku_Board_Parsing.ipynb` is a short (about 10 minute) extra for
people who finish early. It starts with a toy SFT loop on the CPU (the same toy model as the
main notebook's GRPO loop, trained on a label instead of a reward), then fine-tunes Gemma 4 E2B (the smaller sibling of the GRPO notebook's E4B model, so both kernels fit comfortably in 48 GB) with supervised fine-tuning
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
