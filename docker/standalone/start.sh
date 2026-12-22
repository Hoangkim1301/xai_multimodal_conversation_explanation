#!/bin/sh
# Entrypoint for the all-in-one image: prepare the data volume, then run every service.
set -euf

mkdir -p /data/uploads/instances /data/langgraph /data/config /tmp/nginx

# Names the app may be opened under. localhost always works; SIMXAI_ALLOWED_HOSTS adds more
# (comma-separated, without port), and "*" turns the Host check off.
hosts_map=/tmp/nginx/allowed_hosts.map
printf 'default 0;\nlocalhost 1;\n127.0.0.1 1;\n"[::1]" 1;\n' > "$hosts_map"
for host in $(printf '%s' "${SIMXAI_ALLOWED_HOSTS:-}" | tr ',A-Z' ' a-z' | tr -d '\r'); do
    case "$host" in
        "*") printf 'default 1;\nlocalhost 1;\n' > "$hosts_map"; break ;;
        localhost | 127.0.0.1 | "[::1]") ;;
        *[!a-z0-9._:\[\]-]*) echo "Ignoring invalid SIMXAI_ALLOWED_HOSTS entry: $host" >&2 ;;
        *) printf '"%s" 1;\n' "$host" >> "$hosts_map" ;;
    esac
done

exec /usr/bin/supervisord -n -c /etc/simxai/supervisord.conf
