// Runs the model off the main thread so the UI stays responsive while tokens are generated.
import { InterruptableStoppingCriteria, pipeline, TextStreamer } from '@huggingface/transformers'

interface ChatMessage {
  role: string
  content: string
}

export type WorkerRequest =
  | { id: number; op: 'load'; hf: string; dtype: string }
  | {
      id: number
      op: 'generate'
      messages: ChatMessage[]
      maxNewTokens: number
      temperature?: number
      topP?: number
    }
  | { id: number; op: 'unload' }
  | { id: number; op: 'delete'; hf: string }
  | { op: 'interrupt' }

// eslint-disable-next-line @typescript-eslint/no-explicit-any
type Pipe = any

let loaded: { hf: string; pipe: Pipe } | null = null
const stopping = new InterruptableStoppingCriteria()
let queue: Promise<void> = Promise.resolve()

const post = (message: unknown) => self.postMessage(message)

async function dispose() {
  const pipe = loaded?.pipe
  loaded = null
  try {
    await pipe?.dispose?.()
  } catch {
    // already released
  }
}

async function load(id: number, hf: string, dtype: string) {
  if (loaded?.hf === hf) return post({ id, type: 'done' })
  await dispose()
  const progress_callback = (p: unknown) => post({ id, type: 'progress', p })
  const make = (device: string): Promise<Pipe> =>
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    (pipeline as any)('text-generation', hf, { dtype, device, progress_callback })
  const hasGpu = 'gpu' in navigator
  let pipe: Pipe
  let device = hasGpu ? 'webgpu' : 'wasm'
  try {
    pipe = await make(device)
  } catch (error) {
    if (!hasGpu) throw error
    device = 'wasm'
    pipe = await make(device)
  }
  loaded = { hf, pipe }
  post({ id, type: 'done', device })
}

async function generate(req: Extract<WorkerRequest, { op: 'generate' }>) {
  if (!loaded) throw new Error('No model is loaded')
  const { pipe } = loaded
  let tokens = 0
  const streamer = new TextStreamer(pipe.tokenizer, {
    skip_prompt: true,
    skip_special_tokens: true,
    callback_function: (text: string) => post({ id: req.id, type: 'token', text }),
    token_callback_function: () => {
      tokens++
    },
  })
  const options: Record<string, unknown> = {
    max_new_tokens: req.maxNewTokens,
    streamer,
    stopping_criteria: stopping,
    return_full_text: false,
  }
  if (req.temperature && req.temperature > 0) {
    options.do_sample = true
    options.temperature = req.temperature
    if (req.topP) options.top_p = req.topP
  } else {
    options.do_sample = false
  }
  stopping.reset()
  const start = performance.now()
  await pipe(req.messages, options)
  post({ id: req.id, type: 'done', evalCount: tokens, ms: performance.now() - start })
}

/** Removes the model's files from every Cache Storage bucket (Transformers.js caches there). */
async function deleteCached(hf: string) {
  for (const name of await caches.keys()) {
    const cache = await caches.open(name)
    for (const request of await cache.keys()) {
      if (request.url.includes(`/${hf}/`)) await cache.delete(request)
    }
  }
}

self.onmessage = (event: MessageEvent<WorkerRequest>) => {
  const msg = event.data
  if (msg.op === 'interrupt') {
    stopping.interrupt()
    return
  }
  // One job at a time: a second request waits for the first
  queue = queue.then(async () => {
    try {
      if (msg.op === 'load') await load(msg.id, msg.hf, msg.dtype)
      else if (msg.op === 'generate') await generate(msg)
      else if (msg.op === 'unload') {
        await dispose()
        post({ id: msg.id, type: 'done' })
      } else if (msg.op === 'delete') {
        if (loaded?.hf === msg.hf) await dispose()
        await deleteCached(msg.hf)
        post({ id: msg.id, type: 'done' })
      }
    } catch (error) {
      post({
        id: 'id' in msg ? msg.id : -1,
        type: 'error',
        message: error instanceof Error ? error.message : String(error),
      })
    }
  })
}
