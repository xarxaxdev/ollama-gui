# Browser mode

This fork runs the model inside the page instead of calling an Ollama server. The chat interface
is HelgeSverre/ollama-gui (MIT, see LICENSE.md); only the backend layer changed.

## How it works

Every network call in the app goes through `send()` in `src/ollama/client.ts`. With
`VITE_BACKEND=browser`, that function answers from `src/browser/api.ts`, which emulates the few
Ollama endpoints the app uses (tags, ps, show, pull, chat, delete, generate-unload) on top of a
Transformers.js worker (`src/browser/engine.worker.ts`). "Pulling" a model downloads its ONNX
weights into the browser cache; chatting streams tokens from the worker.

- Models: `src/browser/models.ts` (name, Hugging Face repo, dtype) and `src/browser/catalog.json`
  (what the pull dialog suggests). Keep the two in sync.
- Without `VITE_BACKEND=browser` the app behaves exactly like upstream.

## Develop

    bun install
    VITE_BACKEND=browser bun run dev

## Build and deploy

    podman compose up -d --build     # compose.yml routes /tinyllm through Traefik

## Notes

- First load downloads model weights from Hugging Face and the ONNX runtime files from a CDN;
  after that they come from the browser cache.
- WebGPU is used when available, with a WebAssembly fallback (slow).
- The service worker is disabled in this build, and the Vite base is relative so the app works
  under a path prefix.
