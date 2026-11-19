#!/bin/sh
# Entrypoint for the all-in-one image: prepare the data volume, then run every service.
set -eu

mkdir -p /data/uploads/instances /data/langgraph /data/config /tmp/nginx

exec /usr/bin/supervisord -n -c /etc/simxai/supervisord.conf
