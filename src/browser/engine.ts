/** Main-thread handle to the model worker: promise-based calls with progress and token callbacks. */
import type { WorkerRequest } from './engine.worker'

export interface ProgressEvent {
  status?: string
  file?: string
  loaded?: number
  total?: number
}

type WorkerMessage =
  | { id: number; type: 'progress'; p: ProgressEvent }
  | { id: number; type: 'token'; text: string }
  | { id: number; type: 'done'; evalCount?: number; ms?: number; device?: string }
  | { id: number; type: 'error'; message: string }

type Payload<T extends WorkerRequest = WorkerRequest> = T extends { id: number }
  ? Omit<T, 'id'>
  : never

let worker: Worker | undefined
let nextId = 1
const listeners = new Map<number, (message: WorkerMessage) => void>()

function getWorker(): Worker {
  if (!worker) {
    worker = new Worker(new URL('./engine.worker.ts', import.meta.url), { type: 'module' })
    worker.onmessage = (event: MessageEvent<WorkerMessage>) =>
      listeners.get(event.data.id)?.(event.data)
  }
  return worker
}

type Done = Extract<WorkerMessage, { type: 'done' }>

function call(
  payload: Payload,
  onEvent?: (message: WorkerMessage) => void,
  signal?: AbortSignal,
  onAbort?: () => void,
): Promise<Done> {
  const id = nextId++
  const w = getWorker()
  return new Promise((resolve, reject) => {
    const cleanup = () => {
      listeners.delete(id)
      signal?.removeEventListener('abort', abort)
    }
    const abort = () => {
      onAbort?.()
      cleanup()
      reject(new DOMException('aborted', 'AbortError'))
    }
    if (signal?.aborted) return abort()
    signal?.addEventListener('abort', abort, { once: true })
    listeners.set(id, (message) => {
      if (message.type === 'error') {
        cleanup()
        reject(new Error(message.message))
      } else if (message.type === 'done') {
        cleanup()
        resolve(message)
      } else onEvent?.(message)
    })
    w.postMessage({ ...payload, id })
  })
}

export async function load(
  hf: string,
  dtype: string,
  onProgress: (p: ProgressEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  await call(
    { op: 'load', hf, dtype },
    (m) => {
      if (m.type === 'progress') onProgress(m.p)
    },
    signal,
  )
}

export interface GenerateOptions {
  maxNewTokens: number
  temperature?: number
  topP?: number
}

export async function generate(
  messages: { role: string; content: string }[],
  options: GenerateOptions,
  onToken: (text: string) => void,
  signal?: AbortSignal,
): Promise<{ evalCount: number; ms: number }> {
  const done = await call(
    { op: 'generate', messages, ...options },
    (m) => {
      if (m.type === 'token') onToken(m.text)
    },
    signal,
    () => getWorker().postMessage({ op: 'interrupt' } satisfies WorkerRequest),
  )
  return { evalCount: done.evalCount ?? 0, ms: done.ms ?? 0 }
}

export async function unload(): Promise<void> {
  await call({ op: 'unload' })
}

export async function deleteCache(hf: string): Promise<void> {
  await call({ op: 'delete', hf })
}
