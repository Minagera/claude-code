/**
 * Mistral / local OpenAI-compatible provider adapter for Claude Code.
 *
 * Translates the subset of the Anthropic SDK interface used by this codebase
 * into calls against an OpenAI-compatible endpoint (Ollama, vLLM, LM Studio, etc.)
 * running locally on the network — e.g. the Seeed Studio / ashtynn-pve1 box.
 *
 * Environment variables:
 *   MISTRAL_BASE_URL  – base URL of the OpenAI-compatible server
 *                       e.g. http://ashtynn-pve1:11434  (Ollama default)
 *                       or   http://ashtynn-pve1:8000   (vLLM default)
 *                       Defaults to http://localhost:11434
 *   MISTRAL_MODEL     – model name to pass to the server
 *                       e.g. mistral, mistral-nemo:12b, mistral-small, open-mistral-7b
 *                       Defaults to "mistral"
 *   MISTRAL_API_KEY   – API key if the server requires one (optional)
 */

import { randomUUID } from 'crypto'
import type Anthropic from '@anthropic-ai/sdk'

// ---------------------------------------------------------------------------
// Minimal OpenAI request/response types (only what we need)
// ---------------------------------------------------------------------------

interface OAITextContent {
  type: 'text'
  text: string
}

interface OAIImageContent {
  type: 'image_url'
  image_url: { url: string }
}

type OAIUserContent = string | (OAITextContent | OAIImageContent)[]

interface OAIToolCall {
  id: string
  type: 'function'
  function: { name: string; arguments: string }
}

interface OAISystemMessage {
  role: 'system'
  content: string
}

interface OAIUserMessage {
  role: 'user'
  content: OAIUserContent
}

interface OAIAssistantMessage {
  role: 'assistant'
  content: string | null
  tool_calls?: OAIToolCall[]
}

interface OAIToolMessage {
  role: 'tool'
  tool_call_id: string
  content: string
}

type OAIMessage =
  | OAISystemMessage
  | OAIUserMessage
  | OAIAssistantMessage
  | OAIToolMessage

interface OAIFunction {
  name: string
  description?: string
  parameters?: unknown
}

interface OAITool {
  type: 'function'
  function: OAIFunction
}

interface OAIChatRequest {
  model: string
  messages: OAIMessage[]
  max_tokens?: number
  temperature?: number
  stream?: boolean
  tools?: OAITool[]
  tool_choice?: 'auto' | 'none' | 'required'
  stop?: string | string[]
}

interface OAIChoice {
  index: number
  message: OAIAssistantMessage
  finish_reason: string | null
}

interface OAIDelta {
  role?: string
  content?: string | null
  tool_calls?: {
    index: number
    id?: string
    type?: 'function'
    function?: { name?: string; arguments?: string }
  }[]
}

interface OAIStreamChoice {
  index: number
  delta: OAIDelta
  finish_reason: string | null
}

interface OAIStreamChunk {
  id: string
  object: 'chat.completion.chunk'
  created: number
  model: string
  choices: OAIStreamChoice[]
  usage?: { prompt_tokens: number; completion_tokens: number; total_tokens: number }
}

interface OAIChatCompletion {
  id: string
  object: 'chat.completion'
  created: number
  model: string
  choices: OAIChoice[]
  usage: { prompt_tokens: number; completion_tokens: number; total_tokens: number }
}

// ---------------------------------------------------------------------------
// Minimal Anthropic response types we need to produce
// ---------------------------------------------------------------------------

type AnthropicContentBlock =
  | { type: 'text'; text: string }
  | { type: 'tool_use'; id: string; name: string; input: unknown }

type AnthropicStopReason = 'end_turn' | 'max_tokens' | 'stop_sequence' | 'tool_use'

interface AnthropicUsage {
  input_tokens: number
  output_tokens: number
  cache_creation_input_tokens: number
  cache_read_input_tokens: number
}

interface AnthropicMessage {
  id: string
  type: 'message'
  role: 'assistant'
  content: AnthropicContentBlock[]
  model: string
  stop_reason: AnthropicStopReason | null
  stop_sequence: string | null
  usage: AnthropicUsage
}

// Raw stream event types matching @anthropic-ai/sdk BetaRawMessageStreamEvent
type AnthropicStreamEvent =
  | { type: 'message_start'; message: Omit<AnthropicMessage, 'content'> & { content: [] } }
  | { type: 'content_block_start'; index: number; content_block: AnthropicContentBlock }
  | { type: 'content_block_delta'; index: number; delta: { type: 'text_delta'; text: string } | { type: 'input_json_delta'; partial_json: string } }
  | { type: 'content_block_stop'; index: number }
  | { type: 'message_delta'; delta: { stop_reason: string | null; stop_sequence: string | null }; usage: { output_tokens: number } }
  | { type: 'message_stop' }

// ---------------------------------------------------------------------------
// Conversion helpers: Anthropic → OpenAI
// ---------------------------------------------------------------------------

function anthropicSystemToString(
  system: string | { type: string; text: string; cache_control?: unknown }[] | undefined,
): string | undefined {
  if (!system) return undefined
  if (typeof system === 'string') return system
  return system
    .filter(b => b.type === 'text')
    .map(b => b.text)
    .join('\n')
}

function anthropicMessagesToOpenAI(
  messages: { role: string; content: unknown }[],
  systemText: string | undefined,
): OAIMessage[] {
  const result: OAIMessage[] = []

  if (systemText) {
    result.push({ role: 'system', content: systemText })
  }

  for (const msg of messages) {
    const { role, content } = msg

    if (role === 'user') {
      if (typeof content === 'string') {
        result.push({ role: 'user', content })
        continue
      }

      if (!Array.isArray(content)) continue

      // Separate tool_result blocks from other content — OpenAI needs them as
      // distinct "tool" role messages.
      const toolResults: { type: 'tool_result'; tool_use_id: string; content: unknown }[] = []
      const otherBlocks: { type: string; [key: string]: unknown }[] = []

      for (const block of content) {
        if ((block as { type: string }).type === 'tool_result') {
          toolResults.push(block as typeof toolResults[number])
        } else {
          otherBlocks.push(block as typeof otherBlocks[number])
        }
      }

      for (const tr of toolResults) {
        const trContent =
          typeof tr.content === 'string'
            ? tr.content
            : Array.isArray(tr.content)
              ? (tr.content as { type: string; text?: string }[])
                  .filter(b => b.type === 'text')
                  .map(b => b.text ?? '')
                  .join('\n')
              : ''
        result.push({ role: 'tool', tool_call_id: tr.tool_use_id, content: trContent })
      }

      if (otherBlocks.length > 0) {
        const oaiContent = otherBlocks
          .map(b => {
            if (b.type === 'text') {
              return { type: 'text' as const, text: (b.text as string) ?? '' }
            }
            if (b.type === 'image') {
              const src = b.source as { type: string; media_type?: string; data?: string; url?: string }
              const url =
                src.type === 'base64'
                  ? `data:${src.media_type};base64,${src.data}`
                  : (src.url ?? '')
              return { type: 'image_url' as const, image_url: { url } }
            }
            return null
          })
          .filter((x): x is OAITextContent | OAIImageContent => x !== null)

        if (oaiContent.length === 1 && oaiContent[0].type === 'text') {
          result.push({ role: 'user', content: oaiContent[0].text })
        } else if (oaiContent.length > 0) {
          result.push({ role: 'user', content: oaiContent })
        }
      }

      continue
    }

    if (role === 'assistant') {
      if (typeof content === 'string') {
        result.push({ role: 'assistant', content })
        continue
      }

      if (!Array.isArray(content)) continue

      const textBlocks = (content as { type: string; text?: string }[]).filter(b => b.type === 'text')
      const toolUseBlocks = (content as { type: string; id?: string; name?: string; input?: unknown }[]).filter(b => b.type === 'tool_use')

      const text = textBlocks.map(b => b.text ?? '').join('') || null
      const toolCalls: OAIToolCall[] = toolUseBlocks.map(b => ({
        id: b.id ?? randomUUID(),
        type: 'function' as const,
        function: {
          name: b.name ?? '',
          arguments: JSON.stringify(b.input ?? {}),
        },
      }))

      result.push({
        role: 'assistant',
        content: text,
        ...(toolCalls.length > 0 && { tool_calls: toolCalls }),
      })
      continue
    }
  }

  return result
}

function anthropicToolsToOpenAI(tools: { name: string; description?: string; input_schema?: unknown }[]): OAITool[] {
  return tools.map(t => ({
    type: 'function' as const,
    function: {
      name: t.name,
      description: t.description,
      parameters: t.input_schema ?? { type: 'object', properties: {} },
    },
  }))
}

// ---------------------------------------------------------------------------
// Conversion helpers: OpenAI → Anthropic
// ---------------------------------------------------------------------------

function oaiFinishReasonToAnthropic(reason: string | null): AnthropicStopReason {
  if (reason === 'tool_calls') return 'tool_use'
  if (reason === 'length') return 'max_tokens'
  if (reason === 'stop') return 'end_turn'
  return 'end_turn'
}

function oaiResponseToAnthropic(oai: OAIChatCompletion, modelName: string): AnthropicMessage {
  const choice = oai.choices[0]
  const content: AnthropicContentBlock[] = []

  if (choice.message.content) {
    content.push({ type: 'text', text: choice.message.content })
  }

  for (const tc of choice.message.tool_calls ?? []) {
    let input: unknown = {}
    try {
      input = JSON.parse(tc.function.arguments)
    } catch {
      input = {}
    }
    content.push({ type: 'tool_use', id: tc.id, name: tc.function.name, input })
  }

  return {
    id: oai.id,
    type: 'message',
    role: 'assistant',
    content,
    model: modelName,
    stop_reason: oaiFinishReasonToAnthropic(choice.finish_reason),
    stop_sequence: null,
    usage: {
      input_tokens: oai.usage.prompt_tokens,
      output_tokens: oai.usage.completion_tokens,
      cache_creation_input_tokens: 0,
      cache_read_input_tokens: 0,
    },
  }
}

// ---------------------------------------------------------------------------
// Streaming: OpenAI SSE → Anthropic stream events
// ---------------------------------------------------------------------------

async function* parseSSELines(response: Response): AsyncGenerator<string> {
  const reader = response.body?.getReader()
  if (!reader) return

  const decoder = new TextDecoder()
  let buffer = ''

  try {
    while (true) {
      const { done, value } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true })

      const lines = buffer.split('\n')
      buffer = lines.pop() ?? ''

      for (const line of lines) {
        yield line
      }
    }
    // Flush remaining buffer
    if (buffer) yield buffer
  } finally {
    reader.releaseLock()
  }
}

async function* oaiStreamToAnthropicEvents(
  response: Response,
  modelName: string,
  signal?: AbortSignal,
): AsyncGenerator<AnthropicStreamEvent> {
  const msgId = randomUUID()

  // Emit message_start
  yield {
    type: 'message_start',
    message: {
      id: msgId,
      type: 'message',
      role: 'assistant',
      content: [],
      model: modelName,
      stop_reason: null,
      stop_sequence: null,
      usage: { input_tokens: 0, output_tokens: 0, cache_creation_input_tokens: 0, cache_read_input_tokens: 0 },
    },
  }

  let textBlockOpen = false
  let textBlockIndex = 0
  // Maps OAI tool_call index → our content_block index
  const toolCallIndexMap = new Map<number, number>()
  let nextBlockIndex = 0
  let stopReason: string | null = null
  let outputTokens = 0

  for await (const line of parseSSELines(response)) {
    if (signal?.aborted) break

    if (!line.startsWith('data: ')) continue
    const data = line.slice(6).trim()
    if (data === '[DONE]') break

    let chunk: OAIStreamChunk
    try {
      chunk = JSON.parse(data) as OAIStreamChunk
    } catch {
      continue
    }

    const choice = chunk.choices?.[0]
    if (!choice) continue

    if (choice.finish_reason) {
      stopReason = choice.finish_reason
    }

    if (chunk.usage) {
      outputTokens = chunk.usage.completion_tokens
    }

    const delta = choice.delta

    // --- Text delta ---
    if (delta.content != null && delta.content !== '') {
      if (!textBlockOpen) {
        textBlockIndex = nextBlockIndex++
        textBlockOpen = true
        yield {
          type: 'content_block_start',
          index: textBlockIndex,
          content_block: { type: 'text', text: '' },
        }
      }
      yield {
        type: 'content_block_delta',
        index: textBlockIndex,
        delta: { type: 'text_delta', text: delta.content },
      }
    }

    // --- Tool call deltas ---
    if (delta.tool_calls) {
      // Close text block if open before starting tool blocks
      if (textBlockOpen) {
        yield { type: 'content_block_stop', index: textBlockIndex }
        textBlockOpen = false
      }

      for (const tc of delta.tool_calls) {
        const oaiIdx = tc.index

        if (!toolCallIndexMap.has(oaiIdx)) {
          // First chunk for this tool call — emit content_block_start
          const blockIdx = nextBlockIndex++
          toolCallIndexMap.set(oaiIdx, blockIdx)
          yield {
            type: 'content_block_start',
            index: blockIdx,
            content_block: {
              type: 'tool_use',
              id: tc.id ?? randomUUID(),
              name: tc.function?.name ?? '',
              input: {},
            },
          }
        }

        const blockIdx = toolCallIndexMap.get(oaiIdx)!

        // Argument fragment
        if (tc.function?.arguments) {
          yield {
            type: 'content_block_delta',
            index: blockIdx,
            delta: { type: 'input_json_delta', partial_json: tc.function.arguments },
          }
        }
      }
    }
  }

  // Close any open text block
  if (textBlockOpen) {
    yield { type: 'content_block_stop', index: textBlockIndex }
  }

  // Close any open tool blocks
  for (const blockIdx of toolCallIndexMap.values()) {
    yield { type: 'content_block_stop', index: blockIdx }
  }

  yield {
    type: 'message_delta',
    delta: {
      stop_reason: oaiFinishReasonToAnthropic(stopReason),
      stop_sequence: null,
    },
    usage: { output_tokens: outputTokens },
  }

  yield { type: 'message_stop' }
}

// ---------------------------------------------------------------------------
// Stream wrapper with the AbortController that the main query loop checks for
// ---------------------------------------------------------------------------

class MistralStream implements AsyncIterable<AnthropicStreamEvent> {
  /** The Anthropic SDK's Stream class exposes this; the query loop checks for it. */
  controller: AbortController

  private _gen: AsyncGenerator<AnthropicStreamEvent>

  constructor(gen: AsyncGenerator<AnthropicStreamEvent>, controller: AbortController) {
    this._gen = gen
    this.controller = controller
  }

  [Symbol.asyncIterator](): AsyncIterator<AnthropicStreamEvent> {
    return this._gen
  }
}

// ---------------------------------------------------------------------------
// Mistral client factory
// ---------------------------------------------------------------------------

export interface MistralConfig {
  baseUrl: string
  model: string
  apiKey?: string
}

function getMistralConfig(): MistralConfig {
  return {
    baseUrl: (process.env.MISTRAL_BASE_URL ?? 'http://localhost:11434').replace(/\/$/, ''),
    model: process.env.MISTRAL_MODEL ?? 'mistral',
    apiKey: process.env.MISTRAL_API_KEY,
  }
}

async function doFetch(
  config: MistralConfig,
  body: OAIChatRequest,
  signal?: AbortSignal,
): Promise<Response> {
  const headers: Record<string, string> = {
    'Content-Type': 'application/json',
  }
  if (config.apiKey) {
    headers['Authorization'] = `Bearer ${config.apiKey}`
  }

  const response = await fetch(`${config.baseUrl}/v1/chat/completions`, {
    method: 'POST',
    headers,
    body: JSON.stringify(body),
    signal,
  })

  if (!response.ok) {
    const errText = await response.text().catch(() => '(no body)')
    throw new Error(
      `Mistral API error ${response.status} ${response.statusText}: ${errText}`,
    )
  }

  return response
}

function buildRequestBody(
  params: Record<string, unknown>,
  config: MistralConfig,
  streaming: boolean,
): OAIChatRequest {
  const system = anthropicSystemToString(
    params.system as string | { type: string; text: string }[] | undefined,
  )
  const messages = anthropicMessagesToOpenAI(
    (params.messages ?? []) as { role: string; content: unknown }[],
    system,
  )

  const tools =
    Array.isArray(params.tools) && params.tools.length > 0
      ? anthropicToolsToOpenAI(params.tools as { name: string; description?: string; input_schema?: unknown }[])
      : undefined

  const modelName =
    process.env.MISTRAL_MODEL ??
    (typeof params.model === 'string' && params.model !== 'mistral' ? params.model : undefined) ??
    config.model

  return {
    model: modelName,
    messages,
    ...(params.max_tokens != null && { max_tokens: params.max_tokens as number }),
    ...(params.temperature != null && { temperature: params.temperature as number }),
    ...(tools && { tools, tool_choice: 'auto' }),
    stream: streaming,
  }
}

/**
 * Returns an object that implements just enough of the Anthropic SDK interface
 * to satisfy the calls made in services/api/claude.ts:
 *   - anthropic.beta.messages.create({ ...params })             → Promise<AnthropicMessage>
 *   - anthropic.beta.messages.create({ ...params, stream: true }).withResponse()
 *                                                               → { data, response, request_id }
 */
export function createMistralClient(): unknown {
  const config = getMistralConfig()

  const messagesApi = {
    create(
      params: Record<string, unknown>,
      options?: { signal?: AbortSignal; headers?: Record<string, string> },
    ) {
      const isStreaming = params.stream === true

      if (isStreaming) {
        // Return a synchronous object with .withResponse() — matches the Anthropic SDK pattern.
        return {
          withResponse: async () => {
            const body = buildRequestBody(params, config, true)
            const controller = new AbortController()
            const mergedSignal = options?.signal
              ? combineSignals(options.signal, controller.signal)
              : controller.signal

            const response = await doFetch(config, body, mergedSignal)
            const gen = oaiStreamToAnthropicEvents(response, body.model, mergedSignal)
            const stream = new MistralStream(gen, controller)

            return {
              data: stream,
              response,
              request_id: response.headers.get('x-request-id') ?? randomUUID(),
            }
          },
        }
      }

      // Non-streaming — return a Promise<AnthropicMessage>
      return (async () => {
        const body = buildRequestBody(params, config, false)
        const response = await doFetch(config, body, options?.signal)
        const oai = (await response.json()) as OAIChatCompletion
        return oaiResponseToAnthropic(oai, body.model)
      })()
    },
  }

  return {
    beta: {
      messages: messagesApi,
    },
  }
}

// ---------------------------------------------------------------------------
// Utility: merge two AbortSignals
// ---------------------------------------------------------------------------

function combineSignals(a: AbortSignal, b: AbortSignal): AbortSignal {
  const controller = new AbortController()
  const abort = () => controller.abort()
  if (a.aborted || b.aborted) {
    controller.abort()
  } else {
    a.addEventListener('abort', abort, { once: true })
    b.addEventListener('abort', abort, { once: true })
  }
  return controller.signal
}
