/**
 * Emulates the slice of the Ollama REST API the app uses (tags, ps, show, delete, generate-unload,
 * pull, chat) on top of the in-browser engine. client.ts routes here when VITE_BACKEND=browser,
 * so the rest of the app is unchanged.
 */
import * as engine from './engine'
import {
  findModel,
  markInstalled,
  readInstalled,
  unmarkInstalled,
  type BrowserModel,
} from './models'

// eslint-disable-next-line @typescript-eslint/no-explicit-any
type Body = Record<string, any>

const encoder = new TextEncoder()
const message = (error: unknown) => (error instanceof Error ? error.message : String(error))

const json = (data: unknown, status = 200) =>
  new Response(JSON.stringify(data), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
const fail = (status: number, error: string) => json({ error }, status)

/** Name of the model currently held by the worker (null after a reload or an unload). */
let loadedName: string | null = null

function listed(model: BrowserModel) {
  const entry = readInstalled()[model.name]
  return {
    name: model.name,
    model: model.name,
    size: entry?.size ?? 0,
    digest: model.hf,
    modified_at: entry?.at ?? new Date(0).toISOString(),
    details: {
      family: model.family,
      parameter_size: model.paramSize,
      quantization_level: model.dtype,
      format: 'onnx',
    },
  }
}

/** Streams NDJSON like Ollama does. The signal aborts when the consumer cancels the stream. */
function ndjson(
  run: (emit: (data: unknown) => void, signal: AbortSignal) => Promise<void>,
  signal?: AbortSignal,
): Response {
  const controller = new AbortController()
  signal?.addEventListener('abort', () => controller.abort(), { once: true })
  const stream = new ReadableStream<Uint8Array>({
    start(out) {
      const emit = (data: unknown) => {
        try {
          out.enqueue(encoder.encode(JSON.stringify(data) + '\n'))
        } catch {
          // stream already closed
        }
      }
      void (async () => {
        try {
          await run(emit, controller.signal)
        } catch (error) {
          if (!controller.signal.aborted) emit({ error: message(error) })
        }
        try {
          out.close()
        } catch {
          // already closed
        }
      })()
    },
    cancel() {
      controller.abort()
    },
  })
  return new Response(stream, { headers: { 'Content-Type': 'application/x-ndjson' } })
}

async function ensureLoaded(model: BrowserModel, signal?: AbortSignal) {
  if (loadedName === model.name) return
  await engine.load(model.hf, model.dtype, () => {}, signal)
  loadedName = model.name
}

function chat(body: Body, signal?: AbortSignal): Response | Promise<Response> {
  const model = findModel(body.model)
  if (!model || !readInstalled()[model.name])
    return fail(404, `model "${String(body.model)}" is not downloaded yet; pull it first`)

  const messages = ((body.messages ?? []) as Body[]).map((m) => ({
    role: String(m.role),
    content: String(m.content ?? ''),
  }))
  const options = (body.options ?? {}) as Body
  const generation = {
    maxNewTokens:
      typeof options.num_predict === 'number' && options.num_predict > 0
        ? options.num_predict
        : 1024,
    temperature: typeof options.temperature === 'number' ? options.temperature : 0.7,
    topP: typeof options.top_p === 'number' ? options.top_p : undefined,
  }
  const chunk = (content: string, extra: Body = {}) => ({
    model: model.name,
    created_at: new Date().toISOString(),
    message: { role: 'assistant', content },
    done: false,
    ...extra,
  })

  // Not streamed: the app uses this for generated chat titles. Respond once with the full text.
  if (body.stream === false) return nonStreaming(model, messages, generation, signal, chunk)

  return ndjson(async (emit, sig) => {
    const t0 = performance.now()
    await ensureLoaded(model, sig)
    const loadMs = performance.now() - t0
    const { evalCount, ms } = await engine.generate(
      messages,
      generation,
      (text) => emit(chunk(text)),
      sig,
    )
    emit(
      chunk('', {
        done: true,
        done_reason: 'stop',
        total_duration: (performance.now() - t0) * 1e6,
        load_duration: loadMs * 1e6,
        eval_count: evalCount,
        eval_duration: ms * 1e6,
      }),
    )
  }, signal)
}

// Kept separate so the streaming path above stays readable.
async function nonStreaming(
  model: BrowserModel,
  messages: { role: string; content: string }[],
  generation: engine.GenerateOptions,
  signal: AbortSignal | undefined,
  chunk: (content: string, extra?: Body) => Body,
): Promise<Response> {
  try {
    await ensureLoaded(model, signal)
    let text = ''
    await engine.generate(messages, generation, (t) => (text += t), signal)
    return json(chunk(text, { done: true, done_reason: 'stop' }))
  } catch (error) {
    return fail(500, message(error))
  }
}

function pull(body: Body, signal?: AbortSignal): Response {
  const model = findModel(body.model ?? body.name)
  if (!model)
    return fail(404, `"${String(body.model)}" is not available in the browser. Pick one from the list.`)
  return ndjson(async (emit, sig) => {
    emit({ status: 'pulling manifest' })
    const files = new Map<string, number>()
    await engine.load(
      model.hf,
      model.dtype,
      (p) => {
        if (p.status === 'progress' && p.file && p.total) {
          files.set(p.file, p.total)
          emit({
            status: `pulling ${p.file}`,
            digest: p.file,
            total: p.total,
            completed: p.loaded ?? 0,
          })
        }
      },
      sig,
    )
    loadedName = model.name
    markInstalled(
      model.name,
      [...files.values()].reduce((sum, bytes) => sum + bytes, 0),
    )
    emit({ status: 'success' })
  }, signal)
}

export async function browserFetch(
  path: string,
  method: string,
  body: Body | undefined,
  signal?: AbortSignal,
): Promise<Response> {
  try {
    const b = body ?? {}
    switch (`${method} ${path}`) {
      case 'GET tags': {
        const installed = readInstalled()
        return json({ models: Object.keys(installed).flatMap((n) => findModel(n) ?? []).map(listed) })
      }
      case 'GET ps': {
        const model = findModel(loadedName)
        return json({
          models: model ? [{ ...listed(model), size_vram: 0, expires_at: '', context_length: model.contextLength }] : [],
        })
      }
      case 'POST show': {
        const model = findModel(b.model)
        if (!model) return fail(404, `model "${String(b.model)}" not found`)
        return json({
          details: listed(model).details,
          model_info: {
            'general.architecture': model.family,
            [`${model.family}.context_length`]: model.contextLength,
          },
          capabilities: ['completion'],
        })
      }
      case 'POST pull':
        return pull(b, signal)
      case 'POST chat':
        return chat(b, signal)
      case 'POST generate': {
        // The app only uses this to unload a model (keep_alive: 0)
        await engine.unload()
        loadedName = null
        return json({ done: true })
      }
      case 'DELETE delete': {
        const model = findModel(b.model)
        if (!model) return fail(404, `model "${String(b.model)}" not found`)
        await engine.deleteCache(model.hf)
        if (loadedName === model.name) loadedName = null
        unmarkInstalled(model.name)
        return new Response(null, { status: 200 })
      }
      default:
        return fail(404, `${method} /api/${path} is not available in browser mode`)
    }
  } catch (error) {
    return fail(500, message(error))
  }
}
