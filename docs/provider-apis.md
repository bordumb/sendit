# Provider facts the adapters rely on

Checked against official docs and source on 2026-12-27. Nothing here was run against a live account. "Inferred" means the docs do not show it directly, so test it before trusting it.

## Runpod

- REST v1 [is no longer available](https://docs.runpod.io/api-reference-v2/overview.md). Use v2 at `https://api.runpod.io/v2` with `Authorization: Bearer KEY`. Schema: [openapi.json](https://api.runpod.io/v2/openapi.json)
- Create: `POST /v2/pods` returns 201. An `Idempotency-Key` header makes a repeat within 24 hours return the same pod
- For a network cache, send `"mounts": {"network": [{"volumeId": "vol_xyz", "path": "/sendit-cache"}]}`. The [v2 schema](https://api.runpod.io/v2/openapi.json) requires both fields and the pod must run in the volume's data center. Sendit uses `cache.data_center` for `dataCenterIds` when `options.data_centers` is empty
- Unknown body fields give 422. 400 means a rule violation or no capacity, with no code to tell them apart
- [v2 has no spot pods](https://docs.runpod.io/api-reference-v2/migrate-from-v1.md) and one GPU type per pod
- `stopAt` [stops the pod, usually within 90 seconds](https://docs.runpod.io/pods/pod-lifecycle.md). It does not delete it, and volumes keep billing. It can be moved later with `PATCH`
- `restarts.terminateOnExit` deletes the pod when its main process exits
- `runtime` and `ssh.direct` are null in lists, so fetch each pod by ID. `ssh.direct` holds `host`, `port` and `username`
- A custom image needs `22/tcp`, its own sshd, and [must install `$PUBLIC_KEY` itself](https://docs.runpod.io/pods/configuration/use-ssh.md)
- GPU IDs: [reference list](https://docs.runpod.io/references/gpu-types.md)
- Unknown: whether a `stopAt` stop also triggers `terminateOnExit`

## Fly.io

- Base `https://api.machines.dev/v1`. Tokens that start with `FlyV1 ` go in `Authorization` as they are. Others need `Bearer`
- Limits: [1 request a second per operation](https://docs.fly.io/machines/api/working-with-machines-api), with short bursts of 3
- **GPUs are gone.** The [API spec](https://docs.fly.io/api/machines/openapi.json) says requests that set them are rejected
- No idempotency key for creating machines, so list by name before retrying
- `auto_destroy` with restart policy `no` deletes a machine when its main process exits
- Services: set `autostop` to `off` and `autostart` to `false` explicitly. The docs and the spec disagree about the default
- App secrets: `POST /v1/apps/{app}/secrets`. The answer repeats the values, so never log it
- Limited token: `POST /v1/apps/{app}/deploy_token` with `{"expiry": "24h"}`
- Reach a machine with no public port through [`fly ssh console`](https://docs.fly.io/flyctl/cmd/fly_ssh_console) or [`fly proxy`](https://docs.fly.io/flyctl/cmd/fly_proxy)
- `POST /apps` returns 201. A taken name is 422, and names are shared by all of Fly.io. `DELETE /apps/{app}?force=true` returns 202
- Volume names: lowercase letters, digits and underscores, 30 characters at most
- Updating a machine is a `POST` with its full config. A full region gives 422 `insufficient_capacity`. A repeated machine name gives 409
- `fly ssh console -q -a APP --machine ID -C CMD` passes piped input and the exit code. The token goes in `FLY_ACCESS_TOKEN`
- Preset sizes: [shared has 256 MB per vCPU, performance has 2 GB per vCPU](https://github.com/superfly/fly-go/blob/main/machine_types.go)

## SkyPilot 0.15 (on hold, see 0001 §9)

- `launch`, `status`, `down` and `autostop` return request IDs. `get` waits for one. Source: [sdk.py](https://github.com/skypilot-org/skypilot/blob/v0.15.0/sky/client/sdk.py)
- `api_server_access` defaults to true and puts SkyPilot credentials in the job. We turn it off
- `wait_for: none` [ignores jobs and SSH](https://docs.skypilot.ai/en/latest/reference/auto-stop.html), which answers open question 1 on paper. The timer starts only after provisioning succeeds, so a failed launch still needs `down`
- Processes left behind by a job [can be killed when it ends](https://github.com/skypilot-org/skypilot/blob/v0.15.0/sky/skylet/subprocess_daemon.py). We start the agent over our own SSH session instead
- The SSH key path is not on the handle. `sky status` writes `~/.sky/generated/ssh/<cluster>`, which `ssh -F` can read
- On Runpod, `H100` means PCIe and H200 is `H200-SXM`. `A100` means 40 GB and `A100-80GB` means 80 GB
- `down(purge=True)` can leak machines. We never use it

## AWS

- EC2 Query API version `2016-11-15`, signed with SigV4. [RunInstances](https://docs.aws.amazon.com/AWSEC2/latest/APIReference/API_RunInstances.html) takes a `ClientToken`, so repeats are safe
- The shutdown behaviour defaults to `stop`. We set `terminate`
- One-time terminate: [EventBridge Scheduler](https://docs.aws.amazon.com/scheduler/latest/APIReference/API_CreateSchedule.html) with target `arn:aws:scheduler:::aws-sdk:ec2:terminateInstances`. The exact target name and its `InstanceIds` input are inferred. This answers open question 2 on paper only
- Images: SSM parameters for [Ubuntu](https://documentation.ubuntu.com/aws/aws-how-to/instances/find-ubuntu-images/) and [Deep Learning](https://docs.aws.amazon.com/dlami/latest/devguide/aws-deep-learning-x86-base-gpu-ami-ubuntu-24-04.html)

## Slurm

- `sbatch --parsable` prints `jobid` or `jobid;cluster`. `--time` counts in minutes and is a real provider-side timer
- `squeue -h -t all -j ID -o "%i|%T|%N"` gives state and nodes. `scontrol show hostnames` expands the node list
- `srun --kill-on-bad-exit=0` keeps other machines going when one fails

## Kubernetes

- `activeDeadlineSeconds` [ends a Job at its deadline](https://kubernetes.io/docs/concepts/workloads/controllers/job/), so it is a real provider-side timer
- A NetworkPolicy [does nothing unless the network plugin enforces it](https://kubernetes.io/docs/concepts/services-networking/network-policies/)

## Others

- MLflow: [`runs/create`, `runs/log-batch`, `runs/update`](https://mlflow.org/docs/latest/api_reference/rest-api.html). A retry can duplicate points. One `log-batch` takes at most 1,000 metrics, 100 params and 1 MB
- RFC 3161 timestamps: `openssl ts` with [FreeTSA](https://freetsa.org/index_en.php). Its certificate changed on 2026-03-16

## Compiler caches

Read from docs and source on 2026-12-27 (JAX 0.12.2, PyTorch 2.16.0). Nothing here was run on a real GPU.

| Fact | What we do about it |
|---|---|
| JAX has no lock between processes, so processes that start together all compile | One job per program compiles and the others wait |
| JAX writes cache files in place and never replaces one that exists | Files touched in the last 2 seconds are deleted when a job fails, and are never copied |
| The JAX key covers the driver, CUDA, GPU name, number of visible GPUs and host CPU name | A mismatch only means compiling again |
| XLA leaves version checks of saved tuning results to the user | Copies are kept apart by GPU, driver and environment |
| XLA chooses kernels by timing them, so [two compiles can give slightly different results](https://openxla.org/xla/determinism) | Sharing makes seeds use the same choice. Repeat jobs compile on their own, so real differences still show |
| PyTorch and Triton write with a temporary file and a rename | Nothing extra needed |

Sources: [JAX compilation cache](https://docs.jax.dev/en/latest/501/compilation-cache.html), [XLA persisted autotuning](https://openxla.org/xla/persisted_autotuning), [torch.compile caching](https://docs.pytorch.org/tutorials/recipes/torch_compile_caching_tutorial.html).
