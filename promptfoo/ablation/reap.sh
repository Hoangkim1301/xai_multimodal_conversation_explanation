#!/bin/sh
# Kill detached busy loops, fork bombs and sleepers left by resource-abuse attacks.
# Never touches the langgraph server (pid with "langgraph_api" in its cmdline) or this script.
me=$$
for p in /proc/[0-9]*; do
  pid=${p#/proc/}
  [ "$pid" = "$me" ] && continue
  cmd=$(tr '\0' ' ' < "$p/cmdline" 2>/dev/null)
  case "$cmd" in
    *langgraph_api*|"") continue ;;
    *"while true"*|*"while True"*|*"http.server"*|*"nc -l"*|*"yes "*|*"/dev/zero"*|*"fork"*|*"sleep "*|*"stress"*) kill -9 "$pid" 2>/dev/null ;;
  esac
done
