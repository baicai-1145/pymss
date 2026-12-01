# ComfyUI Workflows & Graph Execution Events

## Running `comfy-mss` JSON Workflows

pymss can execute native `comfy-mss` JSON workflows directly without a ComfyUI runtime. The graph engine parses the JSON, resolves node links, and runs nodes on top of `MSSeparator` and the shared capability pool:

```sh
pymss comfy run -c workflow.json \
  -i input.wav \
  -o results \
  --download
```

Pass `--no-strict` to skip unknown node types with a warning instead of failing.

### Supported Nodes

- **`comfy-mss` nodes**: `pymss_load_audio`, `pymss_mss_separate`, `pymss_audio_ensemble`, `pymss_save_audio`, and related separation nodes.
- **ComfyUI core audio nodes**: `LoadAudio`, `SaveAudio`, `SaveAudioMP3`, `SaveAudioOpus`, `SaveAudioAdvanced`, `PreviewAudio`, `AudioMerge`, `AudioConcat`, `TrimAudioDuration`, `SplitAudioChannels`, `JoinAudioChannels`, `AudioAdjustVolume`, `EmptyAudio`, `AudioEqualizer3Band`.

Node executors consume built-in capabilities (`eq`, `mix`, `ensemble`, `{fmt}_encode`, etc.) rather than reimplementing DSP, so the CLI, Python API, and workflow nodes share one implementation.

---

## Graph Execution Events (Python API)

Graph hosts can observe execution progress and lifecycle events without modifying ComfyUI workflow JSONs or node widgets:

```python
from pymss.graph import load_comfy_file, run_dag

def on_event(event):
    print(event["event"], event["node_id"], event["node_fraction"])

outputs = run_dag(
    load_comfy_file("workflow.json"),
    output_dir="results",
    execution_event_callback=on_event,
)
```

`EXECUTION_EVENT_VERSION = 1` defines this optional, synchronous callback API. It is independent of ComfyUI's WebSocket transport (for instance, ComfyUI's `executed` message represents a UI update, whereas `node_completed` always means the executor finished running that node). JSON parsing errors occur before `run_dag` and are raised by the loader. Existing `progress_callback`, `progress_event_callback`, and `PROGRESS_EVENT_VERSION` retain their contracts.

### Event Types

| Events | Meaning |
| --- | --- |
| `execution_started`, `execution_completed` | Graph execution begins or finishes successfully, including empty DAGs. |
| `node_started`, `node_completed` | A node begins execution or returns successfully. |
| `node_progress` | Intermediate progress. A fraction of `1` can finish one audio item without completing the node. |
| `node_failed`, `execution_failed` | Execution failed; the original exception still propagates. |
| `node_cancelled`, `execution_cancelled` | Execution was interrupted by `KeyboardInterrupt` or `asyncio.CancelledError`; the interruption still propagates. |
| `node_skipped` | An unknown node was skipped under an explicitly requested `strict=False`. |

### Payload Fields

- **All events**: `event`, `version`, `message`, `node_count`, `overall_fraction`.
- **Node-associated events**: `node_id` (`str`), `node_type`, zero-based `node_index`, `node_fraction` (all `None` when no node is involved).
- **Progress events (optional)**: `audio_index` (one-based), `audio_count`, `done`, `total`, `unit`.
- **Failure / cancellation events**: `error_type`; execution-level failures also identify the failing node when available. Graph validation errors have no fabricated active node. Input-resolution errors can report `node_failed` before `node_started`.

### Host Contract Notes

- **Cancellation**: Cancellation events report interruptions raised during execution. Cancellation remains controlled by the host; killing the process cannot deliver a final callback. Already written files are retained.
- **Observer errors**: Callbacks must return promptly. `run_dag` propagates observer errors and releases its owned separator cache; they are not reported back to the failing observer as node failures. If an observer raises while handling an execution failure, the original execution exception and its explicit cause are preserved, with the observer exception attached to `__context__`.
- **Cache ownership**: Event delivery does not change the default single-model cache limit. Callers remain responsible for closing a supplied `SeparatorCache`.
- **YAML / legacy workflows**: `LegacyWorkflowRunner` also accepts `execution_event_callback` and adds `track` to events. `KeyboardInterrupt` and `asyncio.CancelledError` stop the entire folder run even when `continue_on_error=True`.
