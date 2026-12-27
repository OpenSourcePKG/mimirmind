# codeeval — coding eval for Claude Code on MimirMind (roadmap 7.20.1)

1. `mine_tasks.py` mines fail-to-pass tasks from local git repos (fix commits that
   change code and tests; verified by running the tests before and after the fix).
   The task file holds repo paths and commit hashes only and lives outside this repo.
2. `run_eval.py` runs each task: Claude Code (headless, isolated config, restricted
   tools) in a throwaway container talks to a local Bifröst bridge, which forwards to
   the MimirMind server under test. Tests are graded in the container against the
   original test files. Results: `<data>/results/<model>/`.

Endpoints and keys are arguments or `CODEEVAL_UPSTREAM` / `CODEEVAL_KEY`, never files here.
