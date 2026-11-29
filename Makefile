GO_MODULES := schema suite data client

# VERSION is stamped into the binary (client.version and `inferometer version`). goreleaser passes its own
# -X main.version={{.Version}}; a plain `make build` uses the nearest tag, or the commit, or 0.0.0-dev.
VERSION ?= $(shell git describe --tags --always --dirty 2>/dev/null || echo 0.0.0-dev)
LDFLAGS := -X main.version=$(VERSION)

.PHONY: test test-python lint build gen vet

test: test-python
	@for m in $(GO_MODULES); do echo "== $$m"; (cd $$m && go test ./...) || exit 1; done

# The catalog-sync process layer (PR body / change decision) is Python; the Go modules stay dependency-free.
test-python:
	@python3 -m unittest discover -s scripts/tests -p 'test_*.py'

vet:
	@for m in $(GO_MODULES); do (cd $$m && go vet ./...) || exit 1; done

lint: vet
	@command -v golangci-lint >/dev/null && for m in $(GO_MODULES); do (cd $$m && golangci-lint run ./...) || exit 1; done || echo "golangci-lint not installed; ran go vet only"

build:
	mkdir -p bin
	cd client && CGO_ENABLED=0 go build -ldflags "$(LDFLAGS)" -o ../bin/inferometer ./cmd/inferometer

# Regenerates schema/run.schema.json from the Go structs in schema/.
gen:
	cd schema && go run ./cmd/genschema
