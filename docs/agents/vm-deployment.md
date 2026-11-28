# Always-on deployment on a VM (any Linux host)

Goal: the Slack group can use the agent at any time without a laptop being on. The system has
no authentication, so nothing is exposed to the internet: Slack and the LLM are reached by
outbound connections only, and the web UI is reached through an SSH tunnel by the operator.

Status: written, not yet run on a real VM. Treat the memory figures as unverified until the
first deploy (see "First deploy checks").

## VM

- Needs: Ubuntu 22.04/24.04, amd64 preferred, at least 4 GB RAM (the backend image is about
  4.7 GB because of torch and SHAP; 8 GB is safer), 40 GB disk, a public IPv4 or IPv6 for SSH.
- Candidates (check each provider's current page for price and stock): Azure for Students
  (free credit, no card), a university-provided VM, Hetzner Cloud CX23 (about 6-7 EUR a month),
  Hostinger KVM 2. Oracle Always Free (Arm) also works in principle, but it needs the arm64
  build and can reclaim idle instances.
- Network: allow SSH (22) only, ideally from your own IP. Open nothing else. The gateway needs
  no inbound port.

## One-time setup

```bash
# Docker (review the script first if you prefer the apt repository route)
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker "$USER"   # log out and in again

# Code. The repository is private: use a read-only deploy key or a fine-grained token that is
# read-only for this repository. Never put either in the repository.
git clone <repo-url> ~/simxai && cd ~/simxai && git checkout dev-long   # or the release branch

# Secrets live outside the repository, readable by you only
sudo mkdir -p /opt/simxai && sudo chown "$USER" /opt/simxai
cp deploy/simxai.env.example /opt/simxai/simxai.env && chmod 600 /opt/simxai/simxai.env
nano /opt/simxai/simxai.env
```

In `simxai.env` set the LLM values (`LLM_PROVIDER`, `LLM_BASE_URL`, `LLM_API_KEY`,
`AGENT_MODEL`; the endpoint must be reachable from the public internet, a Siemens-internal URL
will not be), and for Slack uncomment `COMPOSE_PROFILES=slack` and fill `SLACK_BOT_TOKEN`,
`SLACK_APP_TOKEN` and `SLACK_ALLOWED_CHANNELS`. Leave `FRONTEND_BIND`, `BACKEND_BIND` and
`AGENT_BIND` at `127.0.0.1`.

## Start

```bash
docker compose --env-file /opt/simxai/simxai.env \
  -f deploy/compose.yaml -f deploy/compose.vm-build.yaml up -d --build
```

`compose.vm-build.yaml` builds the images on the VM, so the VM needs no published image. The
first build takes a while and needs the disk space above.
Every service has `restart: unless-stopped`, and Docker starts at boot on Ubuntu, so the system
returns after a crash or a reboot. Check with `docker compose ps` (all `healthy`) and
`docker compose logs slack-gateway`.

## Alternative: pull images, no repository on the VM

Once the images are on GHCR (published by CI on every push to `main`), the VM needs only
`deploy/compose.yaml` and the env file, not the source. Copy the compose file from your laptop
(`scp deploy/compose.yaml azureuser@<vm-ip>:~/simxai/`), log in to GHCR with a token that has
`read:packages` only (`docker login ghcr.io -u <github-user>`, paste the token at the prompt, never
in chat or a file), then:

```bash
docker compose --env-file /opt/simxai/simxai.env -f compose.yaml up -d --no-build
```

Update with `docker compose ... pull` then the same `up -d --no-build`. Pin `IMAGE_TAG` to a
`sha-<commit>` tag to roll back. The packages are private until the repository is public.

## Uploading classifier models (operator only)

Models are uploaded through the web UI, which is not public. From your laptop:

```bash
ssh -L 5173:127.0.0.1:5173 <user>@<vm-ip>    # then open http://localhost:5173
```

Uploaded files execute code when loaded, so only the operator uploads. They are stored in the
`simxai_uploads` volume and survive restarts and redeploys. Do not remove volumes when updating.

## Alerting

Create a check in an uptime monitor that accepts a ping URL (Healthchecks.io-style, period about
5 minutes, grace about 5 minutes) and put its URL in `GATEWAY_HEARTBEAT_URL`. The gateway pings
only while Slack's connection is up and the LangGraph server answers, so a dead process, a
dropped Slack connection or a dead agent all stop the pings and the monitor alerts you.
`docker compose ps` also shows the gateway `unhealthy` in that case.

## Update and roll back

```bash
cd ~/simxai && git fetch && git checkout <commit-or-branch> && git pull --ff-only
docker compose --env-file /opt/simxai/simxai.env \
  -f deploy/compose.yaml -f deploy/compose.vm-build.yaml up -d --build
```

Roll back by checking out the previous commit and running the same command. Volumes are kept.

## Continuous deployment

`.github/workflows/deploy-vm.yml` deploys every commit that passes `Container Images` on `main`.
It runs on a **self-hosted runner installed on the VM**, so GitHub never connects in: no SSH key
is stored in GitHub and no port is opened. If the VM is off, the job waits and runs when the
runner comes back (a queued job is dropped after 24 hours).

What a deploy does: install that commit's `deploy/compose.yaml` and `scripts/vm-health.sh` into
`~/simxai`, log in to GHCR with the job's short-lived token (kept in a temporary Docker config),
pull `sha-<commit>` images, `up -d --no-build`, then wait up to 5 minutes for
`vm-health.sh --containers-only`. On success the tag is saved in `/opt/simxai/last-good-tag`. On
failure the previous good tag is redeployed and the job fails. To roll back by hand, run the
workflow from the Actions tab (`workflow_dispatch`) with an earlier `sha-<commit>` tag.

One-time runner install (on the VM, as `azureuser`, which owns `/opt/simxai/simxai.env` and is in
the `docker` group; the runner must run as that user):

1. GitHub repository, Settings, Actions, Runners, **New self-hosted runner**, Linux x64. The page
   shows the exact download, checksum and `config.sh` commands with a one-hour registration
   token. Run the download and checksum commands in `~/actions-runner`. Never paste the token
   anywhere else.
2. Configure it with the label the workflow expects, then install it as a service:

```bash
./config.sh --url https://github.com/<owner>/<repo> --token <TOKEN>   --labels simxai-vm --name simxai-vm --unattended
sudo ./svc.sh install azureuser && sudo ./svc.sh start
```

3. The runner shows `Idle` in the Runners page. Run the workflow once from the Actions tab.

Safety rules: the repository is private and the workflow has no `pull_request` trigger. Do not
add one, and do not make the repository public while this runner exists: anyone who can run a
workflow on a self-hosted runner can run commands on the VM. The runner uses about 150-300 MB of
RAM. Update the runner when GitHub asks (it self-updates).

## First deploy checks

1. All images build (on an Arm host, watch for packages compiled from source: `numba`/`llvmlite`
   and `spacy` are the likely ones).
2. `docker stats` while idle and during one explanation: confirms the RAM size is enough.
3. From outside the VM, scan the public IP: only port 22 answers.
4. A Slack mention in an allowed channel gets a threaded answer; a mention elsewhere gets none.
5. Stop the agent container: the gateway turns `unhealthy` and the monitor alerts. Start it again.
6. Reboot the VM: everything comes back without a manual command.
7. Measure one explanation request (SHAP/DiCE) for speed. Burstable or shared CPUs may throttle.

## Cost

The VM is a flat monthly price or free credit, depending on the host. The LLM is billed by its
provider and may be the larger running cost; check the provider's rate limits and set a spend
cap there.
