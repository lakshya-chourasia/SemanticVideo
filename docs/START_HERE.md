# AI2SEE  /  Computer vision internship
## Search a video archive using natural language

Your 24-hour assessment window begins when you first sign in to the assessment portal, including Stage 0 reading. Enter your name and email and mark Stage 0 complete to unlock Stage 1. The original deadline stays the same throughout the assessment. Aim for about 3–4 hours of focused work. Use the available window flexibly for understanding, experimentation and implementation. Four checkpoints share the same deadline. You will receive new requirements after each of the first three submissions. You may submit a partial attempt to unlock the next checkpoint. Keep earlier versions reproducible.

Use a coding agent of your choice. We want to see how you delegate, verify results and respond to surprising failures. You can use pretrained weights and open-source libraries. Cite any borrowed code. Keep the footage local, and leave secrets and private chat logs out of your submission.

### Checkpoint 1  /  Find the moment

A reviewer wants to locate a specific moment across two silent videos without scrubbing through both. Build a semantic retrieval baseline that indexes each video once. CLIP is one possible starting point; choose your own models and tools. Search the whole collection for each question in queries.json. Pick a single strongest frame and return its video ID and timestamp in seconds from the start of that clip.

1. Choose a sampling strategy and justify it. Preserve timestamps relative to the supplied MP4.
2. Save your index to disk. A second process must be able to query it without repeating the full indexing pass.
3. Include a contact sheet of the best frame per query with the query ID and timestamp. Inspect one weak or surprising result and give a testable explanation.
4. Record model and weight identifiers, device, frames processed, index size, indexing time and warm query latency.

### Interface for every checkpoint

Use Python 3. Provide a dependency file and these two commands from the repository root. The evaluator will supply different paths, clip IDs and query text. Files are named by video ID. Do not use hardcoded answers, file hashes or source annotations.

    python main.py index --videos videos --out index
    python main.py search --index index --queries queries.json --out answers.json

Input is a JSON array of objects with id and text. Output is a JSON array with exactly one item per input. For example, this illustrates the format using a fictional clip.

    [{"id":"demo","status":"FOUND","video_id":"V9","time_s":12.4,"score":0.74}]

The score is your ranking score. Document its meaning. Each answer will be judged on whether the requested evidence is visible at that point. For an action, choose a frame during the action. For a before/after question, choose the event requested in the question. A correct alternate moment can be reviewed.

### Submit this checkpoint

Create a public GitHub repository for this assessment. Push your runnable code, setup instructions, answers, contact sheet and brief notes to that repository. At each checkpoint, enter the repository URL and full 40-character commit SHA in the assessment portal. The portal verifies the commit and saves a copy of its source files before releasing the next stage. Keep the original MP4s, credentials and secrets out of the public repository. Keep a short agent log with one instruction, one check you ran and the decision you made from that check. Use CHANGELOG.md to record later changes. No slide deck is required.

### How you will be evaluated

The take-home is worth 75 points. We assess retrieval on unseen videos and questions (30), experimentation and reasoning (15), implementation and reproducibility (15), efficiency (10) and verification of AI-generated work (5). A separate 15-minute discussion is worth 25 points. You will answer five standardized questions, three minutes each, without AI assistance.

Read CREDIT.txt for dataset attribution.
