# Role-worker checkpoint

The baseline is local main at `95a8299`. Checkpoint `8caca21` adds the measurement script with the same production harness. The feature implementation is `0575f88`.

Both runs used the installed LFM3-Omni-2B Q4_K_M GGUF with llama-completion on CPU, four generation threads, greedy decoding, seed 42, and warmup disabled. Every inference started a fresh CLI process. Each measurement is one run, so small timing differences include startup and host load.

## First worker decision

The production single-pass planner assigned a worker, the runner constructed its prompt, and the harness parser read the first model response. Passing required the expected role and exactly one correct tool call with the exact arguments. These six cases did not execute the tool. Each generation had a 96-token budget.

| Request | Before | After | Before seconds | After seconds |
|---|---|---|---:|---:|
| Show git status for /work/friday | Pass · git_status | Pass · git_status | 13.90 | 15.48 |
| Show uncommitted changes in the repository /work/friday | Pass · git_status | Pass · git_status | 13.74 | 14.62 |
| Read /work/agenda.txt | Pass · read_file | Pass · read_file | 14.14 | 14.67 |
| Create folder /work/receipts | Pass · create_folder | Pass · create_folder | 14.33 | 15.47 |
| Add a todo called Buy oats | Pass · add_todo | Pass · add_todo | 13.49 | 14.18 |
| Play BTS on Spotify | Pass · open_spotify | Pass · open_spotify | 13.31 | 13.98 |

Median first-decision latency was 13.82 seconds before and 14.64 seconds after.

## End-to-end workflows

Both checkpoints received the same absolute path in an empty fixture directory. The normal planned loop ran with real model inference, JSON-constrained LLM planning when applicable, a fresh local task store, and a 192-token budget per request. Recovery replanning was disabled at both checkpoints. The run counted as successful only when the harness completed, the directory existed, and the expected to-do list was present.

| Workflow | Before calls | After calls | Before seconds | After seconds | Before result | After result |
|---|---:|---:|---:|---:|---|---|
| Create a receipts folder | 3 | 2 | 52.11 | 31.40 | Pass | Pass |
| Create the folder, then add a File receipts to-do | 5 | 5 | 82.33 | 88.79 | Pass | Pass |

The direct-path rule accounts for the saved planning call on folder creation. Both compound runs dispatched files first and calendar second. These fixtures cover local writes. Spotify was evaluated for tool selection only. Live GUI playback and the full daily-task suite were outside this comparison.

## Reproduce

Run the feature version of the script against each checkout by setting `PYTHONPATH` to the revision being evaluated. Pass the same binary and weights each time. For workflow comparisons, start each checkpoint with the same empty fixture path.

```bash
FRIDAY_HEADLESS=1 PYTHONPATH="$CHECKOUT" python "$FEATURE/scripts/compare_worker_roles.py" \
  --binary "$LLAMA_COMPLETION" --model "$GGUF"
```

Add `--workflow simple --fixture "$EMPTY_FIXTURE"` or `--workflow compound --fixture "$EMPTY_FIXTURE"` to run the end-to-end cases. The created receipts directory is available for inspection after the run.
