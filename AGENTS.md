# The Last Vote

A text Mafia game with local AI players, built to test how memory affects their decisions.

## Roles
- Owner (human): decides, runs the code, merges.
- Claude (planner, separate chat): design and task files.
- Antigravity (builder): implements one task file at a time.
- Codex (reviewer and helper): reviews the diff, adds tests, fixes bugs when asked.

## Rules for every agent
- Work only on the current task in `tasks/`. No extra features.
- One branch per task. Only one agent edits a branch at a time.
- Python for the engine. No LangChain or other agent frameworks.
- The game engine decides all rules. A model never does.
- A player never receives another player's hidden role or private notes.
- Run `pytest` before saying a task is done, and show the output.
- Never commit secrets, model files or logs.
- If the task is unclear or looks wrong, stop and ask the owner.

## End of each task, report
1. Files changed
2. Test output
3. Anything assumed or left undone
