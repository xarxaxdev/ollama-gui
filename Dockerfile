# Build stage: static bundle that runs models in the browser (no Ollama server needed)
FROM docker.io/library/node:26-alpine AS build
RUN npm install -g bun
WORKDIR /app
COPY package.json bun.lock ./
# Not --frozen-lockfile: the lockfile may predate the @huggingface/transformers dependency
RUN bun install
COPY . .
ENV VITE_BACKEND=browser
RUN bun run build

# Runtime stage
FROM docker.io/library/nginx:alpine
COPY --from=build /app/dist /usr/share/nginx/html
