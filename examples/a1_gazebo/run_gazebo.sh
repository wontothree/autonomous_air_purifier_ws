#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
if [[ -f /opt/ros/jazzy/setup.bash ]]; then
  source /opt/ros/jazzy/setup.bash
fi
set -u
export PYTHONDONTWRITEBYTECODE=1
# Isolate this simulator from other running worlds and their velocity topics.
export GZ_PARTITION="a1-$(id -u)-$$"
export GZ_IP=127.0.0.1
build="${XDG_CACHE_HOME:-$HOME/.cache}/a1-point-nav/$(printf %s "$PWD" | cksum | cut -d' ' -f1)"
mkdir -p "$build"
cmake -S point_nav/gui -B "$build" --log-level=WARNING
cmake --build "$build" --parallel 2
export GZ_GUI_PLUGIN_PATH="$build${GZ_GUI_PLUGIN_PATH:+:$GZ_GUI_PLUGIN_PATH}"
exec /usr/bin/python3 -u -m point_nav
