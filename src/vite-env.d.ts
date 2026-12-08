/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** Default Ollama URL baked in at build time. "/" means same origin (Docker/nginx proxy). */
  readonly VITE_OLLAMA_URL?: string
  /** "browser" runs models in the page with Transformers.js instead of calling an Ollama server. */
  readonly VITE_BACKEND?: string
}

interface ImportMeta {
  readonly env: ImportMetaEnv
}
