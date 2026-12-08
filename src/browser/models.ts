/**
 * Models the in-browser backend can run, and which ones are "installed" (their weights are in
 * the browser cache). Names follow Ollama's `name:size` convention so the rest of the app works
 * unchanged.
 */
export interface BrowserModel {
  /** Ollama-style reference, e.g. "smollm2:360m". */
  name: string
  /** Hugging Face repo that Transformers.js downloads. */
  hf: string
  /** ONNX weight precision, e.g. "q4" or "q4f16". */
  dtype: string
  family: string
  paramSize: string
  contextLength: number
}

export const BROWSER_MODELS: BrowserModel[] = [
  {
    name: 'smollm2:135m',
    hf: 'HuggingFaceTB/SmolLM2-135M-Instruct',
    dtype: 'q4',
    family: 'llama',
    paramSize: '135M',
    contextLength: 2048,
  },
  {
    name: 'smollm2:360m',
    hf: 'HuggingFaceTB/SmolLM2-360M-Instruct',
    dtype: 'q4',
    family: 'llama',
    paramSize: '360M',
    contextLength: 2048,
  },
  {
    name: 'qwen2.5:0.5b',
    hf: 'onnx-community/Qwen2.5-0.5B-Instruct',
    dtype: 'q4',
    family: 'qwen2',
    paramSize: '0.5B',
    contextLength: 32768,
  },
  {
    name: 'llama3.2:1b',
    hf: 'onnx-community/Llama-3.2-1B-Instruct-q4f16',
    dtype: 'q4f16',
    family: 'llama',
    paramSize: '1B',
    contextLength: 131072,
  },
]

export function findModel(name: unknown): BrowserModel | undefined {
  if (typeof name !== 'string') return undefined
  const ref = name.trim()
  const exact = BROWSER_MODELS.find((m) => m.name === ref)
  if (exact) return exact
  // The pull box suggests bare names ("smollm2"), and Ollama treats a missing tag as ":latest".
  // Resolve both to the first (smallest) size of that family.
  const [base, tag] = ref.split(':')
  if (tag === undefined || tag === 'latest')
    return BROWSER_MODELS.find((m) => m.name.split(':')[0] === base)
  return undefined
}

export interface Installed {
  /** Bytes downloaded when the model was pulled. */
  size: number
  at: string
}

const KEY = 'tinyllm:installed'

export function readInstalled(): Record<string, Installed> {
  try {
    const raw = JSON.parse(localStorage.getItem(KEY) ?? '{}')
    return raw && typeof raw === 'object' ? raw : {}
  } catch {
    return {}
  }
}

function write(value: Record<string, Installed>) {
  try {
    localStorage.setItem(KEY, JSON.stringify(value))
  } catch {
    // storage blocked: models then show as not installed after a reload
  }
}

export function markInstalled(name: string, size: number) {
  write({ ...readInstalled(), [name]: { size, at: new Date().toISOString() } })
}

export function unmarkInstalled(name: string) {
  const all = readInstalled()
  delete all[name]
  write(all)
}
