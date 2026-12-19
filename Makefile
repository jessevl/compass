VERSION := $(shell cat VERSION)

.PHONY: check vet test build image image-cuda dev-up dev-down dev-logs eval

check: vet test

vet:
	go vet ./...
	go run honnef.co/go/tools/cmd/staticcheck@2026.2.2 -checks U1000 ./...

test:
	go test ./...

build:
	CGO_ENABLED=0 go build -trimpath -ldflags "-s -w -X main.version=$(VERSION)" -o bin/compass ./cmd/compass

REVISION := $(shell git rev-parse HEAD 2>/dev/null || echo unknown)
BUILD_ARGS := --build-arg VERSION=$(VERSION) --build-arg REVISION=$(REVISION)

image:
	docker build --target cpu $(BUILD_ARGS) -t compass:$(VERSION) -t compass:dev .

image-cuda:
	docker build --target cuda $(BUILD_ARGS) -t compass:$(VERSION)-cuda .

# The dev instance: container compass-dev on 127.0.0.1:18040, network compass-dev, data in .dev/data.
dev-up: image
	scripts/dev.sh up

dev-down:
	scripts/dev.sh down

dev-logs:
	docker logs --tail 100 -f compass-dev

# Runs the text tasks on the fixtures, and on the article corpus when COMPASS_BENCH_DIR is set, against the dev
# instance (see tools/eval.py).
eval:
	python3 tools/eval.py
