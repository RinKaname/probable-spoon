# AGENTS.md — RinKaname/probable-spoon

> Migrated from Google Jules memories for Google Antigravity.

## Workflow & Preferences

- Before making code changes, enter deep planning mode: ask clarifying questions to confirm assumptions and requirements (avoiding questions whose answers can be derived directly from the codebase). Create an execution plan only after requirements are clear; once approved, execute autonomously without asking for further confirmation unless blocked.

## Architecture & Project Notes

- The repository focuses on a structured sequence-reconstruction machine learning task to recover missing fragments of hand-drawn vector strokes on a 32x32 grid.
- GPU usage is strictly prohibited; all solutions and models must be designed to run entirely on the CPU.
- Do not overwrite the user's original baseline scripts (e.g., solution.py). Instead, create new files for any new approaches to allow side-by-side comparison.
