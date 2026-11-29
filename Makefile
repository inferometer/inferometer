GO_MODULES := schema suite data client

.PHONY: test lint build gen vet

test:
	@for m in $(GO_MODULES); do echo "== $$m"; (cd $$m && go test ./...) || exit 1; done

vet:
	@for m in $(GO_MODULES); do (cd $$m && go vet ./...) || exit 1; done

lint: vet
	@command -v golangci-lint >/dev/null && for m in $(GO_MODULES); do (cd $$m && golangci-lint run ./...) || exit 1; done || echo "golangci-lint not installed; ran go vet only"

build:
	mkdir -p bin
	cd client && CGO_ENABLED=0 go build -o ../bin/inferometer ./cmd/inferometer

# Regenerates schema/run.schema.json from the Go structs in schema/.
gen:
	cd schema && go run ./cmd/genschema
