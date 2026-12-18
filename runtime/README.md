# Blitz C++17 runtime

The host provides model adapters, a receipt store and a task-specific result checker.
The [example](src/main.cpp) uses local callbacks. It requires no model weights or network.
The [header](include/blitz/runtime.hpp) defines the host interface.

## Running on Windows

Run these commands in the repository root.

```powershell
cmake -S runtime -B runtime/build -DBUILD_TESTING=ON
cmake --build runtime/build --config Release
ctest --test-dir runtime/build -C Release --output-on-failure
.\runtime\build\Release\blitz_runtime_demo.exe
```

## Host integration

1. Register each adapter with a distinct ID and a set of exact capability names.
   A callback receives the request and that task's history. It returns an action
   and uncertainty in [0,1], or abstains. Keep adapter code trusted and validate
   each external model response before constructing a candidate.
2. Construct a runtime with a fresh session ID, the model registry, a receipt
   reader and a postcondition checker. The host must keep both verification
   callbacks independent of the model. Use a unique session ID across restarts.
3. Call `observe(task_id, observation)` with a positive, strictly increasing state
   ID per task. New observations invalidate any pending proposal for that task.
   History retains the last 64 observations per task by default.
4. Call `propose(request)`. Each matching model runs once, synchronously. The
   smallest acceptable uncertainty wins, with model ID as the tie breaker.
   Calibrate uncertainty across adapters. The runtime skips failed or invalid
   candidates and returns an empty optional if none qualify. A new request
   replaces the previous pending proposal even if every model abstains.
5. The host must authorize any proposed action separately, check that the state
   remains current, and record a trusted measurement with a unique receipt ID.
   The runtime executes no action itself. Never pass raw model output to a shell.
6. Call `verify(task_id, proposal_id, receipt_id)` before submitting another
   observation. The runtime looks up the original proposal and pulls evidence
   from the host. It matches session, task, proposal, state, action and receipt
   IDs. A source cannot be the proposing model. The host checker must validate
   the source, objective and actual result. Only a successful check can return
   `accepted=true`. A matching verification attempt consumes the proposal even
   on failure. The runtime remembers matched receipt IDs for the session.

## Limits

Calls must be serialized. Mutating reentry fails. Model timeouts, network
transport, privilege boundaries, durable evidence storage and provenance belong
to the host. Identifiers alone cannot authenticate a receipt. Task count and
consumed receipt count grow over the session, so bound session lifetime and
payload sizes in the host. This layer does not load the Python checkpoint or
provide a live CloseCrab or hosted model connection.
