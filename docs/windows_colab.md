# Windows client for remote experiments

The Windows checkout can drive Colab through the official Google Colab CLI in
a dedicated WSL2 distribution. A GitHub push or notebook clone is unnecessary.
The pinned PyPI release is `google-colab-cli==0.6.0`; it requires Python 3.12+
and supports Linux/macOS. This bridge uses its file and kernel-execution APIs.
SSH described on a newer upstream branch is not a feature of this pinned release.
The isolated client also pins `jupyter-kernel-client==0.15.0` and `typer==0.24.1`
to the combination used for the verified execution path. These are client
compatibility pins, not requirements for the remote training process. See the
[released CLI documentation](https://github.com/googlecolab/google-colab-cli/blob/v0.6.0/README.md).

## Install and authenticate once

Run from the repository in PowerShell:

```powershell
.\scripts\colab.ps1 -Mode Install
.\scripts\colab.ps1 -Mode Setup
.\scripts\colab.ps1 -Mode Status
.\scripts\colab.ps1 -Mode Login
.\scripts\colab.ps1 -Mode HfLogin
```

Install creates the dedicated `sensorimotor-colab` distribution (Ubuntu 24.04,
WSL2). It does not replace an existing distribution, change Docker or the default
distribution, or restart Windows. Setup creates a non-sudo Linux user and its
isolated client environment. Linux client
dependencies are separate from the Windows training environment.

`Status` checks local installation and credential-file existence, without reading
token contents or calling a cloud API. `Login` opens the official CLI's OAuth
instructions and lists sessions; it does not allocate a VM. Enter Google's code
in that terminal. `HfLogin` invokes the official Hub Python login API with hidden
input and Git credential storage disabled; enter the HF token there.
HF login stores a local credential, and does not create or upload a repository.
Authentication status, repository access and GPU availability require separate
live checks. `-Mode HfStatus -Arguments @('--repo-id', 'OWNER/REPO')` checks the
cached identity and repository readability without creating or uploading anything.
Never put tokens in source, job JSON or Hydra overrides.

## Source and results

The checkout is visible from WSL at its `/mnt/...` path. The `Remote` mode runs
the transport CLI there with the client environment on PATH:

```powershell
.\scripts\colab.ps1 -Mode Remote -Arguments @('bundle', '--output-dir', 'work/remote/bundle-001')
.\scripts\colab.ps1 -Mode Remote -Arguments @('upload-plan', '--bundle-dir', 'work/remote/bundle-001', '--output-dir', 'work/remote/plan-001', '--session', 'YOUR_EXISTING_SESSION')
```

Use an existing session's exact CLI name. `bundle` and `upload-plan` only write
local files. Follow [remote execution](remote_execution.md) to inspect and execute
the plan. Session allocation is a separate operation; transport never silently
creates one. Run `-Mode Cli -Arguments @('--help')` for the installed official CLI.
The raw CLI also contains lifecycle commands; those have their normal cloud effects.

Source is transferred as an immutable, hash-checked snapshot. It is not a live
two-way filesystem mirror. Submit a new snapshot for changed code rather than
editing an active run's source. Local collection uses an explicit metadata
allowlist; model/optimizer state, dataset binaries and arbitrary archives are not
downloaded by the collector.

Remote training needs its own CUDA-compatible packages and source dependencies.
Installing the local client does not install a GPU training environment. On the
selected remote host, run `scripts/probe_runtime.py --output runtime_probe.json`
before selecting a PyTorch/CUDA build. The probe records device capacity,
software and topology, not training throughput or guaranteed model fit.

## Checkpoints and recovery

Use the [checkpoint contract](checkpointing.md): remote-local temporary spool →
private HF repository → immutable commit receipt. Weights are safetensors;
optimizer/RNG/sampler state remains a separate trusted resume file. The workstation
collects only approved metrics, logs and receipts. HF upload needs an explicitly
configured private repository, a unique run prefix and an authorized credential
on that remote host. A local HF login alone does not inject a token into Colab.
The 2026-09-10 [GPU validation](gpu_validation.md) completed a real private HF
upload, immutable download and bitwise-equal fresh-process continuation. Repeat
the relevant authentication and recovery checks after changing the host, runtime
or destination. No token is included in a source bundle.

## Runtime lifecycle

The official CLI has a keep-alive daemon. Closing the browser or finishing a
training script does not establish that the runtime was released. The separate
`scripts/colab_idle_guard.py` watches one explicitly named session bound to its
exact assignment endpoint and requests endpoint-based release after GPU inactivity.
Its default and maximum idle threshold are
3300 seconds (55 minutes), leaving teardown margin within a one-hour idle limit.
It uses validated activity timestamps, records stop attempts and retries failed
requests. The guard must be started explicitly with the session's activity
heartbeat producer; it is not installed by source transport.

Run the guard with the dedicated WSL client Python and the endpoint captured
from the authorized allocation. This example assumes the repository is the
working directory and `colab` dependencies are in that Python environment:

```shell
python scripts/colab_idle_guard.py --session YOUR_EXISTING_SESSION \
  --endpoint EXACT_ALLOCATION_ENDPOINT --state-dir work/remote/UNIQUE_RUN/guard \
  --allocation-request-unix ALLOCATION_UNIX_TIME --idle-seconds 3300
```

The local alias and one server assignment must initially agree with that exact
endpoint. A failed initial binding exits with code2 and does not claim an active
guard. `binding.json` records identifiers and timestamps without credentials.
The endpoint remains fixed for the guard's lifetime. Each heartbeat download uses
a captured matching session record directly through the official `ContentsClient`,
without resolving a mutable alias again or writing the whole record back. Alias
loss or replacement cannot redirect the heartbeat to another runtime. A failed
heartbeat does not extend the inactivity deadline.

For the audited CLI0.6.0, the guard also attempts a proxy refresh before its first
heartbeat download and then no more than once every1800 seconds. A35-second
bounded child uses the official assignment-list API and cached OAuth without an
interactive login flow. It updates only the existing alias's token and URL,
reloading the current record under the official store's exclusive lock so
concurrent kernel, message-session and daemon fields are retained. A missing or
retargeted alias, ambiguous assignment, expired response or unsupported CLI
version fails without creating an alias or assignment. Refresh outcomes contain
no credentials. Neither success nor failure updates the GPU-activity timestamp;
failed renewal leaves the existing idle-stop policy in force.

A successful guard start is not a shutdown receipt. In CLI0.6.0, a named `stop`
can return zero when the local alias is missing. The guard therefore calls the
official client's `unassign` API for its bound endpoint and confirms absence in
a fresh server assignment listing. It does not use the named `stop` command.
An acknowledged request without confirmed absence remains pending and is retried.
Timeouts and failed confirmation requests cannot produce a success receipt.

For an explicit teardown of the same recorded allocation, run:

```shell
python scripts/colab_idle_guard.py --session YOUR_EXISTING_SESSION \
  --endpoint EXACT_ALLOCATION_ENDPOINT --release-now
```

This operation can release the recorded endpoint after local alias loss. It
never selects another endpoint from the current alias. Exit code0 requires
`release_confirmed: true` and `backend_absent: true`. Status `already_absent`
means the endpoint was absent before this invocation and must not be reported
as a shutdown performed by this invocation. Alias cleanup reloads the store under its
exclusive lock and removes only the matching old record, preserving a new
runtime that reused the name and any other aliases. It does not kill a process
merely because a cached PID exists. The release child has a90-second wall-clock
bound; heartbeat and initial binding children have45-second bounds.

These lifecycle branches have offline regression coverage, including disappearing
aliases, delayed release, request errors and concurrent replacement. A real
teardown receipt and a sustained live-runtime soak remain separate evidence.
Network/service outages can prevent a guaranteed one-hour release despite the
55-minute trigger; failure stays explicit in the guard log. This document does
not assert the current live state of any runtime.

## Proxy expiry and existing-assignment recovery

In CLI0.6.0, a runtime-proxy token can expire while its GPU assignment remains
active. The client's session synchronization checks whether an endpoint still
exists, but does not copy fresh proxy credentials from the assignment listing
into its cached session state. A later execution401/404 can remove the local
alias even though `colab sessions` still lists the backend assignment with an
unknown local name. An unknown alias alone therefore does not prove VM loss.
[Session synchronization](https://github.com/googlecolab/google-colab-cli/blob/v0.6.0/src/colab_cli/common.py),
[Execution error handling](https://github.com/googlecolab/google-colab-cli/blob/v0.6.0/src/colab_cli/commands/execution.py)

Do not use `colab new -s SAME_NAME --gpu G4` as a reconnect command. This release
generates a new notebook UUID on every `new` invocation; reusing the local name
does not guarantee attachment to the existing assignment.
[Session creation](https://github.com/googlecolab/google-colab-cli/blob/v0.6.0/src/colab_cli/commands/session.py)

The bounded recovery procedure uses the official client's `list_assignments()`
to select the exact recorded endpoint and obtain fresh runtime-proxy information.
Read the existing kernel list and confirm the selected kernel through Jupyter's
GET APIs before restoring the same local `SessionState` alias with the fresh
proxy credentials and existing kernel ID. Stop if the assignment or kernel
identity is missing or ambiguous. This path requires no new assignment, kernel
creation/restart, remote code execution or remote file changes. Recheck an
existing result/checkpoint path before continuing work.
[Assignment and proxy APIs](https://github.com/googlecolab/google-colab-cli/blob/v0.6.0/src/colab_cli/client.py),
[Runtime attachment](https://github.com/googlecolab/google-colab-cli/blob/v0.6.0/src/colab_cli/runtime.py)

On2026-09-10, this procedure recovered an existing assignment and its existing
kernel after the local alias had been cleared; previously written files remained
accessible. The refreshed token reported3600 seconds of validity in that
response. This does not guarantee a fixed token lifetime or recovery from an
actually deleted VM. Source transport does not currently automate renewal;
the idle guard's scoped refresh above only handles an alias that still exists.

Not every401/404 demonstrates token expiry. Network or proxy failures require
separate diagnosis. In this release, long-lived execution/REPL/automation calls
can also write their previously captured whole session record after a refresh,
potentially restoring older proxy fields. The keep-alive daemon itself does not
write that record. The guard's atomic refresh avoids stale writes by the refresh
operation; it does not change other CLI writers. Such a writer may also restore
a stale local record after cleanup; that does not recreate a released backend.
Serialize recovery with
outstanding CLI execution where possible, then verify the exact existing
assignment/kernel again. The precise cause of an individual disconnect must not
be inferred from the error code alone.

Keep fresh proxy URLs/tokens only in process memory and the official private
credential/session store. Do not print assignment objects, raw request URLs,
tokens, credential files or unsanitized HTTP exceptions. A recovery receipt
needs only identifiers, timestamps, HTTP outcomes and state-change flags.
Reconnection does not reset the experiment's GPU-inactivity deadline. If recovery
fails and teardown is required, the official client's endpoint-based `unassign`
API can release the exact orphaned assignment without creating a replacement;
the CLI's named `stop` command requires an available local alias.

## Verified path

On 2026-09-10, Windows/WSL source bundling, explicit-session upload, hash-verified
extraction, CUDA execution and metadata-only return completed without a Git push.
Core mixed-precision, latent-objective and private HF recovery checks passed on
one RTX PRO 6000 Blackwell Server Edition. This does not validate another cloud
provider, a long research campaign or distributed training. See the
[validation matrix and limits](gpu_validation.md).

## Other cloud hosts

The same source archive and metadata staging functions work on a Linux SSH host.
The installed OpenSSH client can send a reviewed archive with `scp`, execute the
verified extraction command with `ssh`, and retrieve only the staged metadata.
Provider account setup, SSH public-key registration, actual host/port, host-key
verification and an approved instance quote come first. There is no provider API
key or automatic rental in these scripts. DDP/FSDP is also a separate training
implementation: connecting to several GPUs does not distribute this trainer.

References: [official CLI](https://github.com/googlecolab/google-colab-cli),
[PyPI release](https://pypi.org/project/google-colab-cli/0.6.0/),
[Microsoft WSL commands](https://learn.microsoft.com/en-us/windows/wsl/basic-commands),
[Colab limits](https://research.google.com/colaboratory/faq.html).
