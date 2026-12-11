# Stop the sandbox and delete its containers and networks. tmpfs state disappears with them.
docker compose -f (Join-Path $PSScriptRoot "compose.yaml") down --remove-orphans
