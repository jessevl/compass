#!/bin/sh
# Dev instance of Compass: container compass-dev, published on 127.0.0.1:18040, on the Docker network compass-dev
# (app containers join it and use http://compass-dev:8040), data in .dev/data. Models download into .dev/data on first
# start; set COMPASS_DEV_MODELS to a folder that already holds the model files to mount it read-only instead.
set -e
cd "$(dirname "$0")/.."
case "$1" in
up)
	mkdir -p .dev/data
	set --
	if [ -n "$COMPASS_DEV_MODELS" ]; then
		[ -d "$COMPASS_DEV_MODELS" ] || { echo "COMPASS_DEV_MODELS: no folder $COMPASS_DEV_MODELS" >&2; exit 1; }
		set -- -v "$(cd "$COMPASS_DEV_MODELS" && pwd):/models:ro" -e COMPASS_MODEL_DIRS=/models
	fi
	docker network inspect compass-dev >/dev/null 2>&1 || docker network create compass-dev >/dev/null
	docker rm -f compass-dev >/dev/null 2>&1 || true
	docker run -d --name compass-dev --restart unless-stopped --network compass-dev \
		-p 127.0.0.1:18040:8040 --user "$(id -u):$(id -g)" -e HOME=/tmp \
		-v "$PWD/.dev/data:/data" "$@" \
		-e COMPASS_DEBUG_RAW=${COMPASS_DEBUG_RAW:-0} --memory 6500m --cpu-shares 512 \
		compass:dev >/dev/null
	echo "compass-dev started"
	;;
down)
	docker rm -f compass-dev >/dev/null 2>&1 || true
	;;
token)
	# Writes .dev/tokens.env with a fresh token for each app (mode 600).
	umask 077
	{
		echo "COMPASS_URL=http://127.0.0.1:18040"
		for app in lighthouse drift harbour; do
			t=$(docker exec compass-dev compass token add $app)
			echo "$(echo $app | tr a-z A-Z)_COMPASS_TOKEN=$t"
		done
		t=$(docker exec compass-dev compass token add admin --admin)
		echo "ADMIN_COMPASS_TOKEN=$t"
	} > .dev/tokens.env
	chmod 600 .dev/tokens.env
	echo "wrote .dev/tokens.env"
	;;
*)
	echo "usage: scripts/dev.sh up|down|token"; exit 1
	;;
esac
