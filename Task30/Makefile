.PHONY: run build test fmt vet clean proxy-build proxy-run

run:
	go run ./app

build:
	go build -o bin/ai-chat ./app

test:
	go test ./...

fmt:
	go fmt ./...

vet:
	go vet ./...

clean:
	rm -rf bin

# Task30: прокси к облаку (ключ облака живёт в proxy/.env, не в клиенте).
proxy-build:
	go build -o bin/router-proxy ./cmd/router-proxy

proxy-run: proxy-build
	./bin/router-proxy proxy/.env
