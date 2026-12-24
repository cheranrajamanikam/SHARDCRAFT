.PHONY: build test test-web build-web dev-web serve fmt vet bench clean

BINARY := bin/shardcraft

build:
	go build -o $(BINARY) ./cmd/shardcraft

serve:
	go run ./cmd/shardcraft serve

test:
	go test -race ./...

test-web:
	cd web && npm test -- --run

build-web:
	cd web && npm run build

dev-web:
	cd web && npm run dev

vet:
	go vet ./...

bench:
	go test -bench=. -benchmem ./bench/...

fmt:
	gofmt -w cmd internal pkg bench

clean:
	rm -rf bin web/dist
