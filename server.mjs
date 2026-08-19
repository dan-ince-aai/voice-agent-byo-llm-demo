#!/usr/bin/env node
// The other side of "bring your own LLM": an endpoint that speaks the OpenAI
// schema and is not a model at all.
//
//   npm run byo
//
// The Voice Agent API does not care what is behind base_url. It sends the
// conversation as OpenAI chat completions and reads back streamed tokens, so
// anything that answers in that shape is a valid model, including the twenty
// or so if statements in RULES below. A rule fires in a fraction of a
// millisecond, which is the point worth showing: nothing here is thinking.
//
// It also opens a cloudflared tunnel, because the agent calls this endpoint
// from AssemblyAI's servers and localhost is not reachable from there, then
// publishes agents/byo-llm-local.jsonc pointed at the tunnel.
//
// https://www.assemblyai.com/docs/voice-agents/voice-agent-api/connect-your-own-llm

import http from 'node:http'
import { spawn } from 'node:child_process'
import { aai, loadEnv, publishAgent, readAgent, required, saveEnv } from './lib.mjs'

loadEnv()
required('ASSEMBLYAI_API_KEY', 'get one at https://www.assemblyai.com/dashboard/api-keys')

const PORT = Number(process.env.BYO_PORT) || 3200
const AGENT_FILE = process.env.BYO_AGENT || 'food-claim'
// The tunnel is a public URL, so the endpoint takes a token. The agent sends
// whatever api_key it was published with; this is that key.
const TOKEN = process.env.BYO_LLM_KEY || 'byo-' + Math.random().toString(36).slice(2, 12)
// A mismatched token is reported rather than refused, because a demo that
// 401s in front of a customer over a header name is worse than one that
// answers. Set BYO_STRICT=1 to refuse instead.
const STRICT = /^(1|true|on|yes)$/i.test(process.env.BYO_STRICT ?? '')

// What answers: the rules below, or a real model reached through the
// AssemblyAI LLM gateway on the same key. Switchable while a call is running,
// which is the comparison worth showing: the same endpoint, the same agent,
// and the difference between a lookup and a model is audible.
// https://www.assemblyai.com/docs/llm-gateway/quickstart
let MODE = process.env.BYO_MODE || 'you'

// Voice needs streamed tokens, which rules out more of the catalog than you
// would expect: the Gemini family answers "something went wrong" to
// stream: true, and gpt-oss refuses it outright with a 400. Measured time to
// first token on the rest, which is the number a caller hears as silence:
// qwen3-32B 468ms, gpt-4.1 624ms, gpt-5-nano 810ms, claude-haiku-4-5 1049ms.
// https://www.assemblyai.com/docs/llm-gateway/available-models
const MODEL = process.env.BYO_MODEL || 'gpt-4.1'

// The GPT-5 family thinks before it answers, and on a call that thinking is
// dead air: gpt-5-nano took 3.9 seconds to its first token until this was
// set, and 0.8 with it. Nothing here needs reasoning, so nothing here waits
// for it.
// Rules answer in a fifth of a millisecond, which is the point, and also
// means the thinker box lights and clears before anyone sees it. This pads
// the reply so a room can watch the hand-off happen. It is a demo control,
// not a feature: it makes the call worse on purpose.
let DELAY = Number(process.env.BYO_DELAY || 0)
const pause = (ms) => new Promise((done) => setTimeout(done, ms))

const forVoice = (model) => (/^gpt-5/.test(model) ? { reasoning_effort: 'minimal' } : {})
const GATEWAY = process.env.LLM_GATEWAY_BASE || 'https://llm-gateway.assemblyai.com/v1'

// --- the model -------------------------------------------------------------
// Reporting a problem with a food order, which is the call a delivery company
// takes most and the one most worth getting right: every refund is money, and
// a proportion of these claims are false. So the agent gathers evidence before
// it decides, in a fixed order, and says what it still needs.
//
// The claim is the state of one call. A rules engine with somewhere to put
// four facts handles this conversation better than a model with none.
const claim = {
  order: '4821',
  place: 'Sunrise Tacos',
  total: '32.40',
  courier: 'Priya',
  minutes: 18,
  // Two refunds already this month is what makes this call worth verifying
  // rather than paying out on sight.
  priorRefunds: 2,
  issue: '',
  photos: 0,
  verified: false,
  outcome: '',
}

function claimReset() {
  Object.assign(claim, { issue: '', photos: 0, verified: false, outcome: '' })
  photoCount = 0
  pendingPhoto = null
}

// What the agent still needs before it can settle anything. Everything the
// caller is asked for comes from this one function, so the sequence cannot
// contradict itself.
function outstanding() {
  if (!claim.issue) return 'issue'
  if (claim.photos < 1) return 'photo of the food'
  if (claim.photos < 2) return 'photo of the bag label'
  return ''
}

// What to ask for next, in the caller's terms. Two phrasings each, because
// an agent that repeats itself word for word is the tell that there is nothing
// behind it.
const need = {
  issue: ['What went wrong with it?', 'Tell me what happened.'],
  'photo of the food': ['Send me a photo of what arrived.', 'Still need that photo of the food.'],
  'photo of the bag label': ['Now one of the label on the bag.', 'Just the bag label and we are done.'],
}

let lastSaid = ''
function vary(options) {
  const pick = options.find((option) => option !== lastSaid) ?? options[0]
  lastSaid = pick
  return pick
}

function settle() {
  const first = !claim.outcome
  claim.outcome = claim.priorRefunds >= 2 ? 'with a reviewer' : 'refunded'
  if (claim.priorRefunds >= 2) {
    return first
      ? 'That is enough for me. Third claim this month though, so a reviewer takes it and you will hear tomorrow.'
      : 'It is with a reviewer. You will hear tomorrow.'
  }
  return first ? 'That is enough for me. Thirty two forty is on its way back.' : 'The refund is on its way.'
}

// Every reply that is not about something specific comes through here, so the
// agent can never ask for a photo it already has, or go quiet once it has
// everything. This is the difference between a state machine and a parrot.
function nextAsk() {
  const next = outstanding()
  return next ? vary(need[next]) : settle()
}

const RULES = [
  {
    name: 'what went wrong',
    note: 'missing · cold · spilled · wrong order · never arrived · damaged',
    when: /\b(miss\w*|cold|spill\w*|wrong|never (arriv\w*|came|showed)|didn'?t (arrive|come)|damag\w*|leak\w*|squash\w*|late|soggy|raw|burnt)\b/i,
    say: (said) => {
      const first = !claim.issue
      claim.issue = said.slice(0, 80)
      return (first ? 'Sorry about that. ' : '') + nextAsk()
    },
  },
  {
    name: 'give me a second',
    note: 'one sec · hold on · hang on · give me a minute',
    when: /\b(one (sec|second|moment)|hold on|hang on|give me a|just a (sec|minute)|two seconds)\b/i,
    say: 'Take your time.',
  },
  {
    name: 'are you still there',
    note: 'are you there · can you hear me · hello · you gonna respond',
    when: /\b(are you (there|still|gonna|going to)|you there|can you hear|hello\?|still with me)\b/i,
    say: () => 'I am here. ' + nextAsk(),
  },
  {
    name: 'I already sent it',
    note: 'sent it · already sent · just sent · did you get it',
    when: /\b((already|just) sent|i sent|sent it|sent you|did you get)\b/i,
    say: () =>
      outstanding()
        ? 'Nothing has come through yet. ' + vary(need[outstanding()])
        : nextAsk(),
  },
  {
    name: 'is that it',
    note: 'is that it · what now · what happens · anything else',
    when: /\b(is that it|that'?s it|anything else|what (happens|now|next)|so what|what do you need)\b/i,
    say: () => nextAsk(),
  },
  {
    name: 'refund',
    note: 'refund · money back · credit · replace',
    when: /\b(refund|money back|reorder|credit|compensat\w*|replace)\b/i,
    say: () => nextAsk(),
  },
  {
    name: 'where is my order',
    note: 'where · how long · eta · tracking',
    when: /\b(where|how long|eta|tracking|status)\b/i,
    say: () => 'Delivered ' + claim.minutes + ' minutes ago by ' + claim.courier + ', left at your door.',
  },
  {
    name: 'confirm the order',
    note: 'order number · which order · how much · total',
    when: /\b(order (number|id)|which order|how much|total|receipt)\b/i,
    say: () => claim.place + ', ' + claim.total + ' dollars. That the one?',
  },
  {
    name: 'been here before',
    note: 'again · last time · always · every time',
    when: /\b(again|last time|always|every time|third time|second time)\b/i,
    say: 'Two refunds already this month, so I check this one properly.',
  },
  {
    name: 'thanks',
    note: 'thanks · cheers · that is all · bye',
    when: /\b(thanks|thank you|cheers|nothing else|bye)\b/i,
    say: 'Any time. Reference is four eight two one.',
  },
]

const FALLBACK = 'whatever it is still waiting for'

const textOf = (message) =>
  typeof message?.content === 'string'
    ? message.content
    : (message?.content ?? []).map((part) => part?.text ?? '').join(' ')

// What came back from a tool, if the last thing that happened was a tool
// running. Matched loosely: the result may arrive as a tool role or as a
// message whose content is the JSON the endpoint returned.
function toolResult(messages) {
  for (const message of [...messages].reverse()) {
    if (message.role === 'user') return null
    const body = textOf(message)
    if (message.role === 'tool' || /"status"\s*:/.test(body)) {
      try {
        return JSON.parse(body)
      } catch {
        return {}
      }
    }
  }
  return null
}

const calledAlready = (messages, name) =>
  messages.some(
    (m) => Array.isArray(m.tool_calls) && m.tool_calls.some((t) => t.function?.name === name)
  )

function decide(messages = []) {
  const said = textOf([...messages].reverse().find((m) => m.role === 'user'))
  const asked = textOf([...messages].reverse().find((m) => m.role === 'assistant'))
  const started = process.hrtime.bigint()

  // A tool has just run. Say what it returned. Falling through to the rules
  // here is what made the keypad ask for the card over and over: the rider's
  // last words still say "pay by card", so the same rule fires again.
  const result = toolResult(messages)
  if (result) {
    const ms = Number(process.hrtime.bigint() - started) / 1e6
    const text =
      result.status === 'approved'
        ? `That went through on the card ending ${result.last4}${result.amount ? ', ' + result.amount + ' dollars' : ''}. Anything else?`
        : result.status === 'declined'
          ? 'That card was declined, sorry. Do you want to try a different one?'
          // Anything else came back malformed, and saying "declined" for a
          // platform error would be a lie to the caller.
          : "I could not take the payment on this call. I'll email you a link instead."
    return { said, rule: 'tool result', text, call: null, ms }
  }

  const hit = RULES.find((rule) => {
    // A tool that has already been asked for is not asked for twice.
    if (rule.call && calledAlready(messages, rule.call.name)) return false
    return typeof rule.when === 'function' ? rule.when(said, asked) : rule.when.test(said)
  })
  // hrtime is nanoseconds. This lands around a hundredth of a millisecond,
  // so the number on screen has to be honest about its own scale.
  const ms = Number(process.hrtime.bigint() - started) / 1e6
  return {
    said,
    rule: hit ? hit.name : 'fallback',
    text: typeof hit?.say === 'function' ? hit.say(said) : hit?.say ?? (hit?.call ? '' : nextAsk()),
    call: hit?.call ?? null,
    ms,
  }
}

// --- the other model -------------------------------------------------------
// Pass the request to the gateway and the answer straight back, unchanged and
// unbuffered: the agent must see tokens as they are produced. Everything the
// page shows is read off the stream in passing, never in its way.
async function forward(body, res) {
  const started = process.hrtime.bigint()
  const since = () => Number(process.hrtime.bigint() - started) / 1e6
  const upstream = await fetch(GATEWAY + '/chat/completions', {
    method: 'POST',
    headers: { authorization: process.env.ASSEMBLYAI_API_KEY, 'content-type': 'application/json' },
    // The agent sends the model name it was published with, which means
    // nothing here. Everything else is the agent's request as it arrived.
    body: JSON.stringify({ ...body, model: MODEL, ...forVoice(MODEL) }),
  })

  if (!upstream.ok) {
    const detail = (await upstream.text()).slice(0, 300)
    res.writeHead(502, { 'content-type': 'application/json' })
    res.end(JSON.stringify({ error: { message: detail } }))
    return { text: '', ms: since(), ttft: null, failed: detail }
  }

  if (body.stream === false) {
    const json = await upstream.json()
    res.writeHead(200, { 'content-type': 'application/json' })
    res.end(JSON.stringify(json))
    return { text: json.choices?.[0]?.message?.content ?? '', ms: since(), ttft: null }
  }

  res.writeHead(200, { 'content-type': 'text/event-stream', connection: 'keep-alive' })
  let text = ''
  let ttft = null
  let partial = ''
  for await (const part of upstream.body) {
    if (ttft === null) ttft = since()
    res.write(part)
    // Read the text out of the stream for the page. A chunk can split a line
    // down the middle, so the tail is carried to the next one.
    partial += Buffer.from(part).toString('utf8')
    const lines = partial.split('\n')
    partial = lines.pop() ?? ''
    for (const line of lines) {
      if (!line.startsWith('data: ') || line.includes('[DONE]')) continue
      try {
        text += JSON.parse(line.slice(6)).choices?.[0]?.delta?.content ?? ''
      } catch {}
    }
  }
  res.end()
  return { text, ms: since(), ttft }
}

// The rules as the page shows them. A regex on a projector is unreadable, so
// the alternation is pulled out into the words a caller would actually say,
// with the pattern itself kept for the tooltip. Derived from the live rules,
// so the list cannot drift from what runs.
function triggerWords(rule) {
  if (rule.note) return rule.note
  const source = String(rule.when)
  const group = source.match(/\(([^)]*\|[^)]*)\)/)
  if (!group) return source
  return group[1]
    .split('|')
    .map((word) => word.replace(/\\b|\\w\*|\?/g, '').trim())
    .filter(Boolean)
    .join(' · ')
}

const ruleView = () => [
  ...RULES.map((rule) => ({
    name: rule.name,
    words: triggerWords(rule),
    pattern: String(rule.when),
    does: rule.call ? '→ ' + rule.call.name + ', collected on the keypad' : rule.say,
  })),
  { name: 'fallback', words: 'anything else', pattern: '', does: 'says ' + FALLBACK },
]

// Every field POST /v1/agents accepts, so the page can show the surface
// area rather than just the four things this demo happens to set.
// https://www.assemblyai.com/docs/voice-agents/voice-agent-api/create-agent
const FIELDS = [
  ['name', 'shown in the dashboard'],
  ['system_prompt', 'who the agent is and what it may say'],
  ['greeting', 'spoken on connect, immutable once a session starts'],
  ['voice.voice_id', 'from the documented catalog, immutable once a session starts'],
  ['input.keyterms', 'up to 100 words transcription is biased toward'],
  ['input.transcription_mode', 'balanced · min_latency · max_accuracy'],
  ['input.language_codes', 'restrict what it will hear'],
  ['input.voice_focus', 'near-field · far-field'],
  ['input.voice_focus_threshold', '0 to 1, how hard it drops the room'],
  ['input.turn_detection.min_silence', 'ms of quiet before a turn can end'],
  ['input.turn_detection.max_silence', 'ms before it ends the turn regardless'],
  ['input.turn_detection.interrupt_response', 'whether talking over it cuts it off'],
  ['input.transcription_prompt', 'context for the transcriber'],
  ['output.volume', '0 to 100'],
  ['llm', 'your endpoint: base_url, model, api_key'],
  ['tools', 'http tools, and dtmf_collected_arguments on telephony'],
]

// --- the other use case -----------------------------------------------------
// A ride review, taken over the phone. Nothing about the endpoint changes:
// the same box asks a person what to say. What changes is what is worth
// keeping from the call, which here is three answers rather than a claim.
let USE_CASE = 'claim'

const review = { rating: '', better: '', again: '' }
const reviewReset = () => Object.assign(review, { rating: '', better: '', again: '' })

// The answers as they come. A rating spoken as a word counts as much as one
// typed on the keypad, because on a call people answer before they are asked.
const WORDS = { one: 1, two: 2, three: 3, four: 4, five: 5 }
function noteReview(said) {
  const text = String(said || '')
  const digit = text.match(/\b([1-5])\b/)
  const word = text.toLowerCase().match(/\b(one|two|three|four|five)\b/)
  if (!review.rating && (digit || word)) review.rating = String(digit ? digit[1] : WORDS[word[1]])
  else if (review.rating && !review.better && text.split(/\s+/).length > 2) review.better = text.slice(0, 90)
  if (!review.again && /\b(yes|yeah|sure|of course|definitely|no|nope|not really|never)\b/i.test(text)) {
    review.again = /\b(no|nope|not really|never)\b/i.test(text) ? 'no' : 'yes'
  }
}

const reviewNext = () =>
  !review.rating ? 'rating' : !review.better ? 'one thing better' : !review.again ? 'ride again?' : ''

// --- you, as the model ------------------------------------------------------
// The third answer to "what is behind base_url": a text box. Every inference
// request stops here until somebody writes the reply, which the agent then
// speaks. Slower than either of the others and completely under your hand,
// which is the point being made.
const pending = new Map()
let askId = 0

function askOperator({ said, suggestion, canned }) {
  const id = 'ask-' + ++askId
  return new Promise((resolve) => {
    const settle = (text) => {
      clearTimeout(timer)
      pending.delete(id)
      resolve(text)
    }
    // A caller cannot be left on a dead line while someone types.
    const timer = setTimeout(() => settle('Bear with me one moment.'), 45000)
    pending.set(id, settle)
    broadcast({ type: 'ask', id, said, suggestion, canned })
  })
}

// What is in front of the person answering. The first is whatever the rules
// would have said, so the fast path is one click. The last is silence, which
// is a real answer on a call and the one no model will ever give you.
// Written the way somebody on a support line actually talks: contractions,
// half sentences, and the noises people make while they are still listening.
// A demo falls apart on stiff phrasing faster than on latency.
const CLAIM_ACTIONS = [
  { label: 'photo?', text: "Could you send me a quick photo of what turned up?" },
  { label: 'and the label', text: "Perfect. And one of the label on the bag?" },
  { label: 'refund it', text: "Right, that's enough for me. Refund's on its way." },
  { label: 'goes to review', text: "Because it's the third this month it goes to a reviewer, so you'll hear tomorrow." },
  { label: 'that is annoying', text: "Yeah, that's annoying. Let me sort it." },
]

// /rate is not speech: it sends the keypad tool instead, which is the whole
// reason this use case is the phone one.
const REVIEW_ACTIONS = [
  { label: 'rating?', text: "How would you rate it, one to five?" },
  { label: 'anything better?', text: "What's one thing we could've done better?" },
  { label: 'ride again?', text: "And would you ride with Marcus again?" },
  { label: 'thanks, done', text: "That's everything. Thanks for your time." },
  { label: 'bad time?', text: "No problem, I'll try you another time." },
]

const cannedFor = (suggestion) => [
  { label: suggestion, text: suggestion },
  ...(USE_CASE === 'review' ? REVIEW_ACTIONS : CLAIM_ACTIONS),
  { label: 'mm-hmm', text: 'Mm-hmm.' },
  { label: 'got it', text: 'Got it.' },
  { label: 'one sec', text: "Bear with me one sec." },
  { label: 'say again?', text: "Sorry, say that again?" },
  { label: 'say nothing', text: '' },
].filter((option) => option.label)

// --- watchers --------------------------------------------------------------
// The page listens here, so every decision is on screen as it happens.
const watchers = new Set()
// Opening the page in the middle of a call should show the call, not an
// empty box, so the last few exchanges are kept and replayed on connect.
const history = []
let turns = 0

function remember(turn) {
  history.push(turn)
  while (history.length > 20) history.shift()
}

function broadcast(event) {
  const line = `data: ${JSON.stringify(event)}\n\n`
  for (const res of watchers) res.write(line)
}

// --- OpenAI shapes ---------------------------------------------------------
const chunk = (model, delta, finish = null) =>
  JSON.stringify({
    id: 'chatcmpl-byo',
    object: 'chat.completion.chunk',
    created: Math.floor(Date.now() / 1000),
    model,
    choices: [{ index: 0, delta, finish_reason: finish }],
  })

function authorized(req) {
  const header = req.headers.authorization || req.headers['x-api-key'] || ''
  return header.replace(/^Bearer\s+/i, '').trim() === TOKEN
}

function readJson(req, limit = 1024 * 1024) {
  return new Promise((resolve, reject) => {
    let data = ''
    req.on('data', (part) => {
      data += part
      if (data.length > limit) {
        req.destroy()
        reject(new Error('request too large'))
      }
    })
    req.on('end', () => {
      try {
        resolve(JSON.parse(data || '{}'))
      } catch {
        reject(new Error('invalid JSON body'))
      }
    })
    req.on('error', reject)
  })
}

// --- photos ------------------------------------------------------------------
// A second surface on the same endpoint: the rider opens /photo on their phone
// while they are on the call, sends a picture, and the next thing the agent
// says knows about it.
//
// Nothing here looks at the image. The gateway drops image content silently,
// so a demo that claimed to recognise a photo would be lying; these verdicts
// are scripted, in order, and the picture is passed through only so a room can
// see it arrive. Swapping REVIEWS for a real vision call is a one-line change.
const REVIEWS = [
  {
    verdict: 'the meal laid out: one container tipped, sauce across the others',
    say: () => 'I can see it has gone everywhere. ' + nextAsk(),
  },
  {
    verdict: 'the bag label: order 4821, Sunrise Tacos, matching the receipt',
    say: () => 'Label matches, seal is intact, so it went over in transit. ' + nextAsk(),
  },
  {
    verdict: 'another photo of the same order',
    say: () => nextAsk(),
  },
]
// The photo waiting to be mentioned on the next turn, and the ones already seen.
let pendingPhoto = null
let photoCount = 0

// --- the rider's app ---------------------------------------------------------
// One page for the person with the problem: the call and the camera together,
// which is how it would actually be used. Served from the same process that
// answers the agent's LLM requests, so a photo taken here is context for the
// next sentence spoken there.
//
// The audio below is copied from deployment/browser/server.mjs, character for
// character. That file is the reference client; fixes land there first and are
// copied here, never the other way round.
function riderApp() {
const $ = (id) => document.getElementById(id)
const WIRE_RATE = 24_000

const CAPTURE_WORKLET = `
  class CaptureProcessor extends AudioWorkletProcessor {
    constructor() {
      super();
      this._ratio = sampleRate / ${WIRE_RATE};
      this._pos = 0;
      this._prev = 0;
      this._src = null;
      this._out = null;
    }
    _toPcm(samples, len) {
      const pcm = new Int16Array(len);
      for (let i = 0; i < len; i++) {
        const s = Math.max(-1, Math.min(1, samples[i]));
        pcm[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
      }
      return pcm;
    }
    process(inputs) {
      const ch = inputs[0]?.[0];
      if (!ch) return true;
      if (this._ratio === 1) {
        const pcm = this._toPcm(ch, ch.length);
        this.port.postMessage(pcm.buffer, [pcm.buffer]);
        return true;
      }
      const n = ch.length;
      if (!this._src || this._src.length < n + 1) {
        this._src = new Float32Array(n + 1);
        this._out = new Float32Array(Math.ceil((n + 1) / this._ratio) + 2);
      }
      const src = this._src;
      const out = this._out;
      src[0] = this._prev;
      src.set(ch, 1);
      let outLen = 0;
      let pos = this._pos;
      while (pos < n) {
        const i = Math.floor(pos);
        const frac = pos - i;
        out[outLen++] = src[i] + (src[i + 1] - src[i]) * frac;
        pos += this._ratio;
      }
      this._pos = pos - n;
      this._prev = ch[n - 1];
      if (outLen) {
        const pcm = this._toPcm(out, outLen);
        this.port.postMessage(pcm.buffer, [pcm.buffer]);
      }
      return true;
    }
  }
  registerProcessor('capture', CaptureProcessor);
`

const PLAYBACK_WORKLET = `
  class PlaybackProcessor extends AudioWorkletProcessor {
    constructor() {
      super();
      this._ring = new Float32Array(sampleRate * 30);
      this._writePos = 0;
      this._readPos = 0;
      this._available = 0;
      this._step = ${WIRE_RATE} / sampleRate;
      this._rsPos = 0;
      this._rsPrev = 0;
      // After a gap the speaker sits at zero, so interpolating from the
      // pre-gap _rsPrev would click. Reset it instead.
      this._drained = false;
      this.port.onmessage = (e) => {
        if (e.data === 'stop') {
          this._writePos = this._readPos = this._available = 0;
          this._rsPos = this._rsPrev = 0;
          return;
        }
        const int16 = new Int16Array(e.data);
        // int16[-1] would make _rsPrev NaN, silencing the ring for good.
        if (!int16.length) return;
        if (this._drained) {
          this._rsPrev = 0;
          this._rsPos = 0;
          this._drained = false;
        }
        if (this._step === 1) {
          for (let i = 0; i < int16.length; i++) this._push(int16[i] / 32768);
          return;
        }
        const n = int16.length;
        let pos = this._rsPos;
        while (pos < n) {
          const i = Math.floor(pos);
          const frac = pos - i;
          const a = i === 0 ? this._rsPrev : int16[i - 1] / 32768;
          const b = int16[i] / 32768;
          this._push(a + (b - a) * frac);
          pos += this._step;
        }
        this._rsPos = pos - n;
        this._rsPrev = int16[n - 1] / 32768;
      };
    }
    _push(v) {
      if (this._available < this._ring.length) {
        this._ring[this._writePos] = v;
        this._writePos = (this._writePos + 1) % this._ring.length;
        this._available++;
      }
    }
    process(inputs, outputs) {
      const output = outputs[0];
      const out = output[0];
      const cap = this._ring.length;
      for (let i = 0; i < out.length; i++) {
        if (this._available > 0) {
          out[i] = this._ring[this._readPos];
          this._readPos = (this._readPos + 1) % cap;
          this._available--;
        } else {
          out[i] = 0;
          this._drained = true;
        }
      }
      // Mono source, stereo sink.
      for (let ch = 1; ch < output.length; ch++) output[ch].set(out);
      return true;
    }
  }
  registerProcessor('playback', PlaybackProcessor);
`

const blobUrl = (code) =>
  URL.createObjectURL(new Blob([code], { type: 'application/javascript' }))

let ws, captureCtx, playbackCtx, playback, mic
// About one session in four never answers session.update: no error, no
// close, just silence. It happens to a plain managed agent too, so waiting
// longer does not help. Give it a few seconds, then take a new one.
// Which agent answers: this process, or AssemblyAI's own model. Switching
// takes effect on the next call, and restarts one already running, because
// the model behind a session cannot change underneath it.
let answeredBy = 'you'
const agentId = () => (answeredBy === 'you' ? window.APP.agent : window.APP.managed)

// Which demo is on screen. The endpoint keeps both; this says which one the
// call is about, and swaps the agent, the context line and the panel with it.
let useCase = 'claim'
let lastWanted = false
const onCall = () => ws?.readyState === 1
$('use-claim').onclick = () => setUseCase('claim')
$('use-review').onclick = () => setUseCase('review')

async function setUseCase(which) {
  if (which === useCase) return
  useCase = which
  $('use-claim').classList.toggle('on', which === 'claim')
  $('use-review').classList.toggle('on', which === 'review')
  const phone = which === 'review'
  $('context-title').textContent = phone ? 'Ride review · Marcus' : 'Sunrise Tacos · order 4821'
  $('context-line').textContent = phone
    ? 'Market Street to SFO Terminal 2 · $14.20 · finished 20 minutes ago'
    : '$32.40 · delivered 18 minutes ago'
  // A phone call is not placed from this page: it is dialled.
  $('call').hidden = phone
  $('dial').hidden = !phone || !window.APP.number
  $('dial').textContent = window.APP.number
    ? 'call ' + window.APP.number + (answeredBy === 'them' ? ' · answered by AssemblyAI' : ' · answered by you')
    : 'no number bound'
  $('answers').hidden = !phone
  $('shots').hidden = phone || !onCall()
  if (phone && ws?.readyState <= 1) stop()
  await fetch('/usecase', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ use: which }),
  })
}

// The three answers, as they arrive.
function showAnswers(review, needs) {
  if (!$('answers')) return
  const rows = [
    ['rating', review.rating ? review.rating + ' out of 5' : 'not yet'],
    ['could be better', review.better || 'not yet'],
    ['ride again', review.again || 'not yet'],
  ]
  $('answers').replaceChildren(...rows.map(([k, v]) => {
    const li = document.createElement('li')
    li.append(el('span', 'k', k), el('span', 'v' + (v === 'not yet' ? ' none' : ''), v))
    return li
  }))
}

// The Thinker box is the thing being swapped, so it is the thing you click.
// --- tuning ---
// The file is the source of truth; this shows what it resolves to, takes
// edits on top, and publishes. llm and tools are not in here: they are what
// makes this endpoint the one answering, and the key is not for a page.
let configFile = null

$('tune').onclick = async () => {
  $('drawer').hidden = !$('drawer').hidden
  if ($('drawer').hidden) return
  const out = await fetch('/config').then((res) => res.json())
  configFile = out.editable
  $('config').value = JSON.stringify(out.editable, null, 2)
  $('fields').replaceChildren(
    ...out.fields.map(([field, what]) => {
      const li = document.createElement('li')
      const code = document.createElement('code')
      code.textContent = field
      li.append(code, document.createTextNode(' — ' + what))
      return li
    })
  )
  $('tune-note').textContent = 'editing agents/' + out.file + '.jsonc'
}
$('tune-close').onclick = () => ($('drawer').hidden = true)
$('tune-reset').onclick = () => {
  if (configFile) $('config').value = JSON.stringify(configFile, null, 2)
}

$('tune-apply').onclick = async () => {
  let edits
  try {
    edits = JSON.parse($('config').value)
  } catch (error) {
    $('tune-note').textContent = 'that is not valid JSON: ' + error.message
    return
  }
  $('tune-note').textContent = 'publishing…'
  const out = await fetch('/config', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ edits }),
  }).then((res) => res.json())
  $('tune-note').textContent = out.ok
    ? 'published · hang up and call again to hear it'
    : 'could not publish: ' + out.error
}

$('c-thinker').onclick = () => setAnswerer(answeredBy === 'you' ? 'them' : 'you')

function setAnswerer(who) {
  if (who === answeredBy) return
  if (who === 'them' && !window.APP.managed) return
  answeredBy = who
  // A browser call picks its agent when it connects. A phone call cannot:
  // the number has to be moved to the other agent.
  if (useCase === 'review') {
    $('dial').textContent = 'moving the number…'
    fetch('/answerer', {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ who }),
    })
      .then((res) => res.json())
      .then((out) => {
        $('dial').textContent = out.number
          ? 'call ' + out.number + (who === 'them' ? ' · answered by AssemblyAI' : ' · answered by you')
          : 'no number bound'
      })
  }
  const pane = $('reply-pane')
  pane.classList.toggle('off', who === 'them')
  $('reply-off').hidden = who !== 'them'
  if (who === 'them') $('composer').hidden = true
  const part = $('c-thinker')
  part.querySelector('b').textContent = who === 'you' ? 'Your endpoint' : 'AssemblyAI'
  part.querySelector('span').textContent =
    who === 'you' ? 'simulating in-house thinker' : 'their model · click to swap'
  const live = ws?.readyState <= 1
  if (live) { stop(); start() }
}

let readyTimer
let attempts = 0

async function addWorklet(ctx, code, name) {
  const url = blobUrl(code)
  try {
    await ctx.audioWorklet.addModule(url)
  } finally {
    URL.revokeObjectURL(url)
  }
  return new AudioWorkletNode(ctx, name)
}

function setState(state, detail) {
  $('state').className = 'state ' + state
  $('state').textContent = detail || state
}

// --- transcript ---
let partial = null
function say(who, text) {
  if (partial && who === 'you') partial.remove()
  const row = document.createElement('div')
  row.className = 'bubble ' + who
  row.textContent = text
  $('talk').append(row)
  $('talk').scrollTop = $('talk').scrollHeight
  return row
}
function partialYou(text) {
  if (!partial) {
    partial = say('you', text)
    partial.classList.add('faint')
  } else {
    partial.textContent = text
    $('talk').scrollTop = $('talk').scrollHeight
  }
}

async function start() {
  $('call').disabled = true
  setState('connecting', attempts ? 'still connecting' : 'connecting')
  try {
    const { token } = await fetch('/token').then((res) => res.json())

    captureCtx = new AudioContext({ sampleRate: WIRE_RATE })
    playbackCtx = new AudioContext({ sampleRate: WIRE_RATE })
    await Promise.all([captureCtx.resume(), playbackCtx.resume()])

    playback = await addWorklet(playbackCtx, PLAYBACK_WORKLET, 'playback')
    playback.connect(playbackCtx.destination)

    mic = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: false, autoGainControl: false },
    })
    const capture = await addWorklet(captureCtx, CAPTURE_WORKLET, 'capture')
    captureCtx.createMediaStreamSource(mic).connect(capture)

    const url = new URL('wss://agents.assemblyai.com/v1/ws')
    url.searchParams.set('token', token)
    ws = new WebSocket(url)
    let ready = false

    capture.port.onmessage = ({ data }) => {
      if (!ready || ws.readyState !== 1) return
      const bytes = new Uint8Array(data)
      let binary = ''
      for (let i = 0; i < bytes.length; i += 0x8000) {
        binary += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000))
      }
      ws.send(JSON.stringify({ type: 'input.audio', audio: btoa(binary) }))
    }

    ws.onopen = () => {
      ws.send(JSON.stringify({ type: 'session.update', session: { agent_id: agentId() } }))
      readyTimer = setTimeout(() => {
        if (ready) return
        if (attempts >= 2) {
          setState('error', 'the session never started, try again')
          stop()
          return
        }
        attempts += 1
        stop()
        start()
      }, 4500)
    }

    ws.onmessage = ({ data }) => {
      const msg = JSON.parse(data)
      // The session events are the only place the parts of a voice agent
      // are visible: silence detection, the moment a turn is judged over,
      // a reply cut off mid-word. Forward them so the other screen can show
      // which one just did something.
      signal(msg.type, msg.status)
      switch (msg.type) {
        case 'session.ready':
          ready = true
          attempts = 0
          // On a call: the camera is on screen until it ends.
          if (useCase !== 'review') $('shots').hidden = false
          $('mute').hidden = false
          clearTimeout(readyTimer)
          setState('live', 'on the call')
          $('call').disabled = false
          $('call').textContent = 'End call'
          $('call').classList.add('live')
          $('shoot').disabled = false
          break
        case 'input.speech.started':
          playback?.port.postMessage('stop')
          break
        case 'reply.audio': {
          const raw = atob(msg.data)
          const bytes = new Uint8Array(raw.length)
          for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i)
          playback?.port.postMessage(bytes.buffer, [bytes.buffer])
          break
        }
        case 'reply.done':
          if (msg.status === 'interrupted') playback?.port.postMessage('stop')
          break
        case 'transcript.user.delta':
          partialYou(msg.text)
          break
        case 'transcript.user':
          partial?.remove()
          partial = null
          say('you', msg.text)
          break
        case 'transcript.agent':
          say('agent', msg.text)
          break
        case 'session.error':
          setState('error', msg.message)
          break
      }
    }

    ws.onclose = () => reset()
    ws.onerror = () => { setState('error', 'connection failed'); reset() }
  } catch (error) {
    setState('error', error.message)
    reset()
  }
}

function stop() {
  clearTimeout(readyTimer)
  if (ws?.readyState === 1) {
    ws.send(JSON.stringify({ type: 'session.end' }))
    const socket = ws
    setTimeout(() => { if (socket.readyState === 1) socket.close() }, 2000)
  } else {
    ws?.close()
  }
  playback?.port.postMessage('stop')
  mic?.getTracks().forEach((track) => track.stop())
  captureCtx?.close()
  playbackCtx?.close()
  captureCtx = playbackCtx = playback = mic = null
  // The endpoint says what it is still short of, so the camera can ask for
// exactly the thing being waited on rather than sitting there inert.
new EventSource('/events').onmessage = ({ data }) => {
  const event = JSON.parse(data)
  if (event.type !== 'claim') return
  const wanted = /photo/.test(event.needs || '')
  // Remembered, so switching to the phone demo and back does not lose the
  // fact that a photo is still outstanding.
  lastWanted = wanted
  // Nothing photo-shaped on screen until the agent asks for one.
  // Whether a photo is being waited on changes the emphasis, not whether the
  // panel is there: it belongs to the call.
  $('shots').classList.toggle('wanted', wanted)
  $('wanted').textContent = wanted ? 'waiting for the ' + event.needs : ''

  // The agent asked for a picture, so put the camera in front of them
  // rather than making them find it. When the claim is settled, let it go:
  // a page holding a camera open after it needs one is a page nobody trusts.
  if (wanted) {
    openCamera()
    $('shots').scrollIntoView({ behavior: 'smooth', block: 'nearest' })
  } else if (!event.needs) {
    closeCamera()
  }
}

reset()
}

function reset() {
  // Not setState(idle) unconditionally: the socket closes right after a
  // session error, and wiping the reason off the screen is how you end up
  // staring at 'not connected' wondering what happened.
  const failed = $('state').classList.contains('error')
  $('call').disabled = false
  $('call').textContent = 'Call support'
  $('call').classList.remove('live')
  $('shoot').disabled = true
  $('shots').hidden = true
  $('mute').hidden = true
  muted = false
  $('mute').classList.remove('on')
  $('mute').textContent = 'Mute mic'
  closeCamera()
  if (!failed) setState('idle', 'not connected')
}

// Talking over the demo without the agent joining in. The track is disabled
// rather than the stream stopped: audio keeps flowing, it is just silence,
// so nothing decides the line has dropped.
let muted = false

$('mute').onclick = () => {
  muted = !muted
  mic?.getAudioTracks().forEach((track) => (track.enabled = !muted))
  $('mute').classList.toggle('on', muted)
  $('mute').textContent = muted ? 'Unmute' : 'Mute mic'
  setState('live', muted ? 'muted, it cannot hear you' : 'on the call')
}

$('call').onclick = () => (ws?.readyState <= 1 ? stop() : start())

// Fire and forget: a demo screen is not worth delaying audio for.
function signal(type, status) {
  fetch('/event', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ type, status }),
    keepalive: true,
  }).catch(() => {})
}

// --- the camera ---
// Opened on demand: a page that grabs the camera before anyone asks looks
// like spyware, and the agent asks for a photo when it wants one.
const canvas = document.createElement('canvas')
let stream

async function openCamera() {
  if (stream) return
  $('shoot').hidden = false
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: 'environment', width: { ideal: 1280 } },
    })
    $('cam').srcObject = stream
    $('camera').hidden = false
    $('open-cam').hidden = true
  } catch (error) {
    // Some browsers only hand over a camera on a tap. Leave the button
    // there, lit, rather than pretending the request never happened.
    $('open-cam').hidden = false
    $('open-cam').disabled = false
    $('shot-note').hidden = false
    $('shot-note').textContent = 'tap to open the camera'
  }
}

function closeCamera() {
  stream?.getTracks().forEach((track) => track.stop())
  stream = null
  $('camera').hidden = true
  $('open-cam').hidden = false
  $('shoot').hidden = true
}

$('open-cam').onclick = openCamera

$('shoot').onclick = async () => {
  const video = $('cam')
  const scale = Math.min(1, 900 / Math.max(video.videoWidth, video.videoHeight))
  canvas.width = Math.round(video.videoWidth * scale)
  canvas.height = Math.round(video.videoHeight * scale)
  canvas.getContext('2d').drawImage(video, 0, 0, canvas.width, canvas.height)
  const dataUrl = canvas.toDataURL('image/jpeg', 0.7)

  $('shot-note').hidden = false
  $('shot-note').textContent = 'sending…'
  const out = await fetch('/photo', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ image: dataUrl }),
  }).then((res) => res.json()).catch(() => ({ ok: false }))

  const thumb = document.createElement('img')
  thumb.src = dataUrl
  thumb.className = 'thumb'
  $('sent').append(thumb)
  $('shot-note').textContent = out.ok ? 'sent' : 'that did not send'
  if (!out.ok || ws?.readyState !== 1) return

  setState('live', 'looking at your photo')

  // Your endpoint sees the photo itself and puts it in front of whatever is
  // answering. AssemblyAI's model never touches this process, so it has to
  // be told in the conversation, or it will describe a photo it was never
  // shown.
  if (answeredBy === 'them' && out.verdict) {
    ws.send(JSON.stringify({ type: 'conversation.message', role: 'user',
      content: 'I have just sent a photo. It shows ' + out.verdict + '.' }))
    // The message has to land before a turn is asked for, or the reply
    // answers the one before it.
    setTimeout(() => ws.send(JSON.stringify({ type: 'reply.create' })), 700)
    return
  }

  // Do not make the rider say "sent it".
  ws.send(JSON.stringify({ type: 'reply.create' }))
}

reset()
}

const riderPage = () => `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>Assembly Eats</title>
<style>
  :root { --bg:#f5f3eb; --card:#fff; --ink:#1d1b16; --ink-2:#55534d; --ink-3:#8f8d87;
          --line:#e3e0d6; --accent:#3923c7; --accent-soft:#f0eefb; --live:#01762f; --bad:#d92d20;
          --mono:"Modern Gothic Mono","JetBrains Mono",ui-monospace,monospace; }
  *,*::before,*::after { box-sizing:border-box; margin:0; padding:0; }
  [hidden] { display:none !important; }
  body { font-family:system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--ink-2);
         min-height:100vh; display:flex; justify-content:center;
         padding:20px 16px calc(20px + env(safe-area-inset-bottom)); }
  main { width:100%; max-width:460px; display:flex; flex-direction:column; gap:14px; }

  .order { padding:16px 18px; border-radius:16px; background:var(--card); border:1px solid var(--line); }
  .order h1 { font-size:17px; font-weight:600; color:var(--ink); }
  .order p { margin-top:3px; font-size:13.5px; color:var(--ink-3); }
  .order .state { float:right; font-family:var(--mono); font-size:11px; color:var(--ink-3); }
  .order .state.live { color:var(--live); }
  .order .state.error { color:var(--bad); }
  .order .state.connecting { color:var(--accent); }

  button { width:100%; height:52px; border:0; border-radius:14px; background:var(--accent);
           color:#fff; font-size:16px; font-weight:500; cursor:pointer; }
  button:disabled { opacity:.35; cursor:default; }
  button.live { background:var(--bad); }
  button.ghost { background:var(--card); color:var(--accent); border:1px solid var(--line); }

  #talk { display:flex; flex-direction:column; gap:8px; min-height:180px; max-height:44vh;
          overflow-y:auto; padding:4px; }
  .bubble { max-width:85%; padding:10px 13px; border-radius:16px; font-size:15px; line-height:1.4; }
  .bubble.you { align-self:flex-end; background:var(--accent); color:#fff; border-bottom-right-radius:5px; }
  .bubble.you.faint { opacity:.55; }
  .bubble.agent { align-self:flex-start; background:var(--card); color:var(--ink);
                  border:1px solid var(--line); border-bottom-left-radius:5px; }

  .shots { padding:14px; border-radius:16px; background:var(--card); border:1px solid var(--line);
           display:flex; flex-direction:column; gap:10px; }
  .shots h2 { font-size:13px; font-weight:600; color:var(--ink); }
  .shots.wanted { border-color:var(--accent); box-shadow:0 0 0 3px var(--accent-soft); }
  #card[hidden] { display:none; }
  .four { display:flex; gap:8px; }
  .four input { flex:1; height:52px; padding:0 14px; border:1px solid var(--line);
                border-radius:14px; font-family:var(--mono); font-size:20px; letter-spacing:4px;
                text-align:center; color:var(--ink); background:var(--bg); }
  .four button { flex:0 0 110px; }
  #wanted { font-size:13px; color:var(--accent); }
  #wanted:empty { display:none; }
  .shots p.help { font-size:13px; line-height:1.45; color:var(--ink-3); }
  #camera[hidden] { display:none; }
  #cam { width:100%; aspect-ratio:4/3; object-fit:cover; border-radius:12px; background:#000; }
  #sent { display:flex; gap:6px; flex-wrap:wrap; }
  .thumb { width:54px; height:54px; object-fit:cover; border-radius:8px; border:1px solid var(--line); }
  #shot-note { font-family:var(--mono); font-size:11px; color:var(--accent); }
  #shot-note[hidden] { display:none; }
  .watch { text-align:center; font-family:var(--mono); font-size:11px; }
  .watch a { color:var(--ink-3); }
</style>
</head>
<body>
<main>
  <div class="order">
    <span class="state idle" id="state">not connected</span>
    <h1>Sunrise Tacos</h1>
    <p>Order 4821 · $32.40 · delivered 18 minutes ago by Priya</p>
  </div>

  <button id="call">Call support</button>

  <div id="talk"></div>


  <div class="shots" id="shots">
    <h2>Photos</h2>
    <p id="wanted"></p>
    <p class="help">If support asks for a picture, open the camera and send one. It reaches the
       agent while you are still talking.</p>
    <button class="ghost" id="open-cam">Open camera</button>
    <div id="camera" hidden>
      <video id="cam" autoplay playsinline muted></video>
    </div>
    <button id="shoot" disabled>Take photo</button>
    <div id="sent"></div>
    <p id="shot-note" hidden></p>
  </div>

  <p class="watch"><a href="/watch" target="_blank">what the endpoint sees →</a></p>
</main>
<script>window.APP = ${JSON.stringify({ agent: AGENT_ID }).replace(/</g, '\\u003c')}</script>
<script>(${riderApp.toString()})();</script>
</body>
</html>`


// --- server ----------------------------------------------------------------
let TUNNEL = ''
let AGENT_ID = ''
// Whatever number rings this agent, looked up rather than configured, so
// the page cannot advertise a number that was rebound somewhere else.
let NUMBER = ''
// The same claim agent answered by AssemblyAI instead of this process, so
// the page can put the two side by side without changing anything else.
let MANAGED_ID = ''
// The phone use case: a different agent, on a number, answered by the same
// endpoint.
let REVIEW_ID = ''
let REVIEW_NUMBER = ''
let REVIEW_MANAGED_ID = ''

// Put a number on an agent. Imported numbers are preferred: the managed ones
// on this account route to a SIP host that does not resolve, so they ring and
// die. https://www.assemblyai.com/docs/voice-agents/voice-agent-api/twilio-own-number
async function bindNumber(agentId) {
  try {
    const { phone_numbers: numbers = [] } = await aai('/phone-numbers')
    const mine = numbers.find((n) => n.agent_id === agentId)
    if (mine) return mine.phone_number
    const pick = numbers.find((n) => n.type === 'imported') ?? numbers[0]
    if (!pick) return ''
    await aai(`/phone-numbers/${encodeURIComponent(pick.phone_number)}/agent`, {
      method: 'PUT',
      body: { agent_id: agentId },
    })
    return pick.phone_number
  } catch {
    return ''
  }
}

async function findNumber(agentId) {
  try {
    const { phone_numbers: numbers = [] } = await aai('/phone-numbers')
    return numbers.find((n) => n.agent_id === agentId)?.phone_number ?? ''
  } catch {
    return ''
  }
}

const server = http.createServer(async (req, res) => {
  res.setHeader('cache-control', 'no-store')

  if (req.url === '/events') {
    res.writeHead(200, { 'content-type': 'text/event-stream', connection: 'keep-alive' })
    res.write(`data: ${JSON.stringify({ type: 'hello', turns })}\n\n`)
    for (const past of history) res.write(`data: ${JSON.stringify(past)}\n\n`)
    watchers.add(res)
    req.on('close', () => watchers.delete(res))
    return
  }

  if (req.url === '/v1/chat/completions' && req.method === 'POST') {
    let body
    try {
      body = await readJson(req)
    } catch (error) {
      res.writeHead(400, { 'content-type': 'application/json' })
      res.end(JSON.stringify({ error: { message: error.message } }))
      return
    }
    const ok = authorized(req)
    if (!ok && STRICT) {
      res.writeHead(401, { 'content-type': 'application/json' })
      res.end(JSON.stringify({ error: { message: 'bad api key' } }))
      broadcast({ type: 'turn', said: '', rule: 'rejected', text: 'bad api key', ms: 0, ok })
      return
    }

    const said = textOf([...(body.messages ?? [])].reverse().find((m) => m.role === 'user'))
    turns += 1

    // The caller's words go up the instant they arrive, before anything has
    // answered them. Watching a call is watching this half first.
    const turn = {
      type: 'turn', id: 'turn-' + turns, phase: 'asked', at: Date.now(), said,
      ok, turns, mode: MODE, model: MODE === 'model' ? MODEL : body.model || 'assembly-rules',
      messages: body.messages ?? [], streamed: body.stream !== false,
      rule: '', text: '', ms: 0, ttft: null,
    }
    remember(turn)
    broadcast(turn)

    // A photo that arrived since the last turn outranks whatever the rider
    // said: they took it in order to be asked about it.
    const photo = pendingPhoto
    pendingPhoto = null

    if (DELAY) await pause(DELAY)

    if (MODE === 'model') {
      // The model is told what the photo shows, in words, because the image
      // itself cannot survive the gateway.
      const withPhoto = photo
        ? {
            ...body,
            messages: [
              ...(body.messages ?? []),
              {
                role: 'system',
                content:
                  'The rider has just sent a photo of their order. It shows ' +
                  photo.verdict +
                  '. Refer to it, and say what you need next.',
              },
            ],
          }
        : body
      const out = await forward(withPhoto, res)
      Object.assign(turn, {
        phase: 'answered', rule: out.failed ? 'gateway error' : 'model',
        text: out.failed || out.text, ms: out.ms, ttft: out.ttft,
      })
      broadcast(turn)
      console.log(`${MODEL} (${out.ttft ? out.ttft.toFixed(0) + 'ms to first token, ' : ''}${out.ms.toFixed(0)}ms) ← ${said.slice(0, 60)}`)
      return
    }

    const model = body.model || 'assembly-rules'
    if (USE_CASE === 'review') noteReview(said)
    let { rule, text, call, ms } = photo
      ? { rule: 'photo ' + photoCount, text: photo.say(), call: null, ms: 0.01 }
      : decide(body.messages)

    // In you mode the rules still run, but only to fill the box in front of
    // the person answering.
    // The agent gives up on a request that has said nothing for a few
    // seconds and sends the same turn again, which wipes whatever was half
    // typed. Answering the socket immediately and keeping it warm stops it
    // asking twice; the words follow whenever the person is ready.
    let opened = false
    if (MODE === 'you') {
      const waited = process.hrtime.bigint()
      if (body.stream !== false) {
        res.writeHead(200, { 'content-type': 'text/event-stream', connection: 'keep-alive' })
        res.write(`data: ${chunk(model, { role: 'assistant', content: '' })}\n\n`)
        opened = true
      }
      const beat = setInterval(() => opened && res.write(`data: ${chunk(model, { content: '' })}\n\n`), 2000)
      const suggestion =
        USE_CASE === 'review'
          ? { rating: "How would you rate the ride, one to five?",
              'one thing better': "What's one thing we could've done better?",
              'ride again?': "And would you ride with Marcus again?" }[reviewNext()] ??
            "That's everything. Thanks for your time."
          : text
      text = await askOperator({ said, suggestion, canned: cannedFor(suggestion) })
      clearInterval(beat)
      ms = Number(process.hrtime.bigint() - waited) / 1e6
      rule = 'typed'
      call = null
    }
    // The camera follows what the agent actually said, not what the rules
    // inferred. In you mode a person writes the words, so asking for a
    // picture in any phrasing has to count.
    const asksForPhoto = /\b(photo|picture|pic|snap|camera|label on the bag)\b/i.test(text || '')
    broadcast({
      type: 'claim',
      claim,
      needs: asksForPhoto
        ? claim.photos < 1 ? 'photo of the food' : 'photo of the bag label'
        : outstanding(),
    })
    if (USE_CASE === 'review') broadcast({ type: 'review', review, needs: reviewNext() })
    Object.assign(turn, {
      phase: 'answered', rule, ms,
      text: call ? `calls ${call.name}(${JSON.stringify(call.arguments)})` : text,
    })
    broadcast(turn)
    console.log(`${rule} (${ms.toFixed(3)}ms) ← ${said.slice(0, 60)}`)

    // Not streaming is for curl. The agent always streams.
    if (body.stream === false) {
      res.writeHead(200, { 'content-type': 'application/json' })
      res.end(
        JSON.stringify({
          id: 'chatcmpl-byo',
          object: 'chat.completion',
          created: Math.floor(Date.now() / 1000),
          model,
          choices: [{ index: 0, message: { role: 'assistant', content: text }, finish_reason: 'stop' }],
        })
      )
      return
    }

    // Already open when a person was typing into it.
    if (!opened) {
      res.writeHead(200, { 'content-type': 'text/event-stream', connection: 'keep-alive' })
    }
    if (call) {
      // The shape a client expects for a function call, streamed the same way
      // a model would send it.
      res.write(
        `data: ${chunk(model, {
          role: 'assistant',
          content: '',
          tool_calls: [
            {
              index: 0,
              id: 'call_byo_' + turns,
              type: 'function',
              function: { name: call.name, arguments: JSON.stringify(call.arguments) },
            },
          ],
        })}\n\n`
      )
      res.write(`data: ${chunk(model, {}, 'tool_calls')}\n\n`)
      res.write('data: [DONE]\n\n')
      res.end()
      return
    }

    if (!opened) res.write(`data: ${chunk(model, { role: 'assistant', content: '' })}\n\n`)
    // Word by word with no pause between them. Voice wants tokens as early as
    // possible, and here they are all ready before the first one is sent.
    for (const word of text.match(/\S+\s*/g) ?? []) {
      res.write(`data: ${chunk(model, { content: word })}\n\n`)
    }
    res.write(`data: ${chunk(model, {}, 'stop')}\n\n`)
    res.write('data: [DONE]\n\n')
    res.end()
    return
  }

  // The page the demo runs on: the call, the camera, and the box that
  // answers it.
  if ((req.url === '/' || req.url === '/watch' || req.url === '/photo') && req.method === 'GET') {
    res.writeHead(200, { 'content-type': 'text/html' })
    res.end(onePage())
    return
  }

  // A session token for the browser call. The API key stays here.
  if (req.url === '/token') {
    try {
      const token = await aai('/token?product=voice_agent&expires_in_seconds=60')
      res.writeHead(200, { 'content-type': 'application/json' })
      res.end(JSON.stringify(token))
    } catch (error) {
      console.error(error.message)
      res.writeHead(502, { 'content-type': 'application/json' })
      res.end(JSON.stringify({ error: 'token request failed' }))
    }
    return
  }

  // A photo from the camera. Nothing here looks at it: the verdicts are
  // scripted, and the picture is passed through so a room can see it land.
  if (req.url === '/photo' && req.method === 'POST') {
    const body = await readJson(req, 6 * 1024 * 1024).catch(() => ({}))
    if (!body.image) {
      res.writeHead(400, { 'content-type': 'application/json' })
      res.end(JSON.stringify({ ok: false }))
      return
    }
    const review = REVIEWS[Math.min(photoCount, REVIEWS.length - 1)]
    claim.photos += 1
    photoCount += 1
    pendingPhoto = review
    broadcast({ type: 'photo', at: Date.now(), image: body.image, verdict: review.verdict, index: photoCount })
    broadcast({ type: 'claim', claim, needs: outstanding() })
    console.log(`photo ${photoCount} received`)
    res.writeHead(200, { 'content-type': 'application/json' })
    // The uploader is told what the photo is taken to show, so it can pass
    // it on to a model that never sees this process.
    res.end(JSON.stringify({ ok: true, verdict: review.verdict }))
    return
  }

  // On a phone call, who answers is not a client-side switch: the number
  // rings one agent. Flipping it moves the number.
  if (req.url === '/answerer' && req.method === 'POST') {
    const body = await readJson(req).catch(() => ({}))
    const wanted = body.who === 'them' ? REVIEW_MANAGED_ID : REVIEW_ID
    if (!REVIEW_NUMBER || !wanted) {
      res.writeHead(200, { 'content-type': 'application/json' })
      res.end(JSON.stringify({ ok: false, number: REVIEW_NUMBER }))
      return
    }
    try {
      await aai(`/phone-numbers/${encodeURIComponent(REVIEW_NUMBER)}/agent`, {
        method: 'PUT',
        body: { agent_id: wanted },
      })
      console.log(`${REVIEW_NUMBER} now rings ${body.who === 'them' ? 'AssemblyAI' : 'your endpoint'}`)
      res.writeHead(200, { 'content-type': 'application/json' })
      res.end(JSON.stringify({ ok: true, number: REVIEW_NUMBER }))
    } catch (error) {
      console.error(error.message)
      res.writeHead(502, { 'content-type': 'application/json' })
      res.end(JSON.stringify({ ok: false, error: error.message }))
    }
    return
  }

  // --- tuning the agent, mid-demo ---------------------------------------
  // Everything the create-agent API takes, editable, then published and
  // heard on the next call. The body is rebuilt from the agent file rather
  // than from a GET, because credentials are write-only: read one back,
  // publish it again, and the llm key goes with it.
  // https://www.assemblyai.com/docs/voice-agents/voice-agent-api/create-agent
  if (req.url === '/config' && req.method === 'GET') {
    try {
      const file = USE_CASE === 'review' ? 'ride-review' : 'food-claim'
      const agent = readAgent(file, { fatal: false })
      // llm and tools are what make this endpoint the one answering, and the
      // key inside is not for a page to hold.
      const { llm, tools, ...editable } = agent
      res.writeHead(200, { 'content-type': 'application/json' })
      res.end(JSON.stringify({ file, editable, fields: FIELDS }, null, 2))
    } catch (error) {
      res.writeHead(502, { 'content-type': 'application/json' })
      res.end(JSON.stringify({ error: error.message }))
    }
    return
  }

  if (req.url === '/config' && req.method === 'POST') {
    try {
      const body = await readJson(req)
      const file = USE_CASE === 'review' ? 'ride-review' : 'food-claim'
      const agent = readAgent(file, { fatal: false })
      // The edits sit on top of the file, so llm and tools survive untouched.
      const next = { ...agent, ...body.edits, input: { ...agent.input, ...(body.edits?.input ?? {}) } }
      const out = await publishAgent(next, { name: file, reuseByName: true })
      console.log(`Tuned ${file} → ${out.id}`)
      broadcast({ type: 'tuned', file, id: out.id })
      res.writeHead(200, { 'content-type': 'application/json' })
      res.end(JSON.stringify({ ok: true, id: out.id }))
    } catch (error) {
      console.error(error.message)
      res.writeHead(502, { 'content-type': 'application/json' })
      res.end(JSON.stringify({ ok: false, error: error.message }))
    }
    return
  }

  // Which demo is on screen.
  if (req.url === '/usecase' && req.method === 'POST') {
    const body = await readJson(req).catch(() => ({}))
    USE_CASE = body.use === 'review' ? 'review' : 'claim'
    claimReset()
    reviewReset()
    history.length = 0
    turns = 0
    broadcast({ type: 'clear' })
    broadcast({ type: 'usecase', use: USE_CASE, review, needs: reviewNext() })
    console.log(`Use case: ${USE_CASE}`)
    res.writeHead(200, { 'content-type': 'application/json' })
    res.end(JSON.stringify({ use: USE_CASE }))
    return
  }

  // What a person typed into the box, answering a request that is still open.
  if (req.url === '/reply' && req.method === 'POST') {
    const body = await readJson(req).catch(() => ({}))
    const settle = pending.get(body.id)
    // '' is a deliberate answer, not a missing one.
    if (settle) settle(String(body.text ?? '').slice(0, 400))
    res.writeHead(200, { 'content-type': 'application/json' })
    res.end(JSON.stringify({ ok: Boolean(settle) }))
    return
  }

  // What the call is doing, straight from the session socket the page holds.
  if (req.url === '/event' && req.method === 'POST') {
    const body = await readJson(req).catch(() => ({}))
    if (body.type) broadcast({ type: 'signal', event: body.type, status: body.status ?? '' })
    res.writeHead(204).end()
    return
  }
  if (req.url === '/mode' && req.method === 'POST') {
    const body = await readJson(req).catch(() => ({}))
    if (body.mode && ['rules', 'model', 'you'].includes(body.mode)) MODE = body.mode
    if (body.delay !== undefined) DELAY = Math.max(0, Math.min(3000, Number(body.delay) || 0))
    broadcast({ type: 'mode', mode: MODE, model: MODEL, delay: DELAY })
    console.log(`Answering with: ${MODE === 'rules' ? RULES.length + ' rules' : MODE === 'you' ? 'an in-house thinker, simulated' : MODEL}`)
    res.writeHead(200, { 'content-type': 'application/json' })
    res.end(JSON.stringify({ mode: MODE, model: MODEL, delay: DELAY }))
    return
  }

  if (req.url === '/clear' && req.method === 'POST') {
    history.length = 0
    turns = 0
    claimReset()
    broadcast({ type: 'claim', claim, needs: outstanding() })
    broadcast({ type: 'clear' })
    res.writeHead(200, { 'content-type': 'application/json' })
    res.end(JSON.stringify({ ok: true }))
    return
  }

  if (req.url === '/health') {
    res.writeHead(200, { 'content-type': 'application/json' })
    res.end(JSON.stringify({ ok: true, mode: MODE, model: MODEL, delay: DELAY, rules: RULES.length, tunnel: TUNNEL }))
    return
  }

  res.writeHead(404, { 'content-type': 'text/plain' })
  res.end('not found')
})

// --- page ------------------------------------------------------------------
function clientApp() {
const $ = (id) => document.getElementById(id)
const feed = $('feed')  // absent on the simple page

// --- the two boxes ---
// The responder holds the call: it is listening, deciding a turn ended, or
// speaking, which is nearly all of the time. The thinker is this process, and
// it only exists between a finished question and a finished answer.
// Each part lights when it is the one doing something. Held on where the
// state lasts (someone is speaking), flashed where it is a moment (a turn
// being judged complete).
const timers = {}
function light(id, hold) {
  $(id).classList.add('on')
  clearTimeout(timers[id])
  if (hold !== 'sticky') timers[id] = setTimeout(() => $(id).classList.remove('on'), hold ?? 900)
}
function dim(id) {
  clearTimeout(timers[id])
  $(id).classList.remove('on')
}
function busy(thinking) {
  if (thinking) light('c-thinker', 'sticky')
  else dim('c-thinker')
}

let speaking = false
// Set on the first delta of a burst so transcription flashes once as the
// words start, rather than sitting lit through the whole sentence.
let transcribing = false

function signal(event, status) {
  $('lastevent').textContent = event + (status ? ' · ' + status : '')
  switch (event) {
    case 'session.ready':
      for (const id of ['c-vad', 'c-stt', 'c-turn', 'c-thinker', 'c-tts']) dim(id)
      clearBarge()
      speaking = false
      transcribing = false
      break

    // Held until speech stops, because that is exactly what it is telling
    // you: someone is talking right now.
    case 'input.speech.started':
      light('c-vad', 'sticky')
      transcribing = false
      // The same signal, mid-reply, is the thing interruption detection is
      // for. Whether it actually interrupted is not known until the reply
      // finishes and says so.
      if (speaking) {
        $('c-barge').classList.remove('confirmed')
        $('c-barge').classList.add('detected')
        $('barge-sub').textContent = 'detected, waiting on the reply'
      }
      break

    case 'input.speech.stopped':
      dim('c-vad')
      break

    // The first word arriving is the moment worth showing.
    case 'transcript.user.delta':
      if (transcribing) break
      transcribing = true
      light('c-stt', 1100)
      break

    // A final transcript is the turn being called: you have stopped.
    case 'transcript.user':
      transcribing = false
      light('c-turn', 1200)
      break

    case 'reply.started':
      speaking = true
      light('c-tts', 'sticky')
      $('c-barge').classList.add('armed')
      $('barge-sub').textContent = 'talk over it'
      break

    case 'reply.done':
      speaking = false
      dim('c-tts')
      if (status === 'interrupted') {
        // Confirmed by the reply itself: it was cut off mid word.
        $('c-barge').classList.remove('detected')
        $('c-barge').classList.add('confirmed')
        $('barge-sub').textContent = 'cut it off'
        setTimeout(clearBarge, 2600)
      } else {
        // It ran to the end, so whatever was detected came to nothing.
        clearBarge()
      }
      break

    case 'session.ended':
      speaking = false
      for (const id of ['c-vad', 'c-stt', 'c-turn', 'c-tts']) dim(id)
      clearBarge()
      break
  }
}

function clearBarge() {
  $('c-barge').classList.remove('armed', 'detected', 'confirmed')
  $('barge-sub').textContent = 'only while it speaks'
}
let keypadTimer
function keypadLit() {
  clearTimeout(keypadTimer)
  $('keypad').classList.add('on')
  keypadTimer = setTimeout(() => $('keypad').classList.remove('on'), 5000)
}

// --- what is answering ---
function showMode(mode, model) {
  for (const button of document.querySelectorAll('.mode')) {
    button.classList.toggle('on', button.dataset.mode === mode)
  }
  $('thinker-sub').textContent =
    mode === 'model' ? model : mode === 'you' ? 'simulating in-house thinker' : window.BYO.rules.length + ' rules'
  if (mode !== 'you') $('composer').hidden = true
}

for (const button of document.querySelectorAll('.mode')) {
  button.onclick = async () => {
    const out = await fetch('/mode', {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ mode: button.dataset.mode }),
    }).then((res) => res.json())
    showMode(out.mode, out.model)
  }
}

// --- the box that answers ---
let asking = null

function ask(event) {
  asking = event.id
  $('composer').hidden = false
  if ($('asked-line')) $('asked-line').textContent = '“' + (event.said || 'the call opened') + '”'
  $('reply').value = event.suggestion || ''
  $('canned').replaceChildren(
    ...(event.canned ?? []).map((option) => {
      const button = el('button', 'canned-line' + (option.text ? '' : ' quiet'), option.label)
      button.onclick = () => send(option.text)
      return button
    })
  )
  $('reply').focus()
  $('reply').select()
}

async function send(text) {
  if (!asking) return
  if ($('asked-line')) $('asked-line').textContent = 'nothing waiting'
  const id = asking
  asking = null
  $('composer').hidden = true
  await fetch('/reply', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ id, text }),
  })
}

$('say').onclick = () => send($('reply').value)
$('reply').onkeydown = (e) => { if (e.key === 'Enter') send($('reply').value) }
$('clear').onclick = () => fetch('/clear', { method: 'POST' })

if ($('delay')) $('delay').onchange = () =>
  fetch('/mode', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ delay: Number($('delay').value) }),
  })
if ($('delay')) $('delay').value = String(window.BYO.delay ?? 0)

// --- the rules, as the server holds them ---
// What the agent has gathered, and what it is still short of. The refund
// decision is made from exactly these four lines, so they are on screen.
function showClaim(claim, needs) {
  if (!$('claim')) return
  const rows = [
    ['order', claim.place + ' · ' + claim.order + ' · $' + claim.total, ''],
    ['issue', claim.issue || 'not stated yet', claim.issue ? 'done' : ''],
    ['photos', claim.photos + ' of 2', claim.photos >= 2 ? 'done' : ''],
    ['checked', claim.photos >= 2 ? 'label matches 4821' : 'waiting on photos', claim.photos >= 2 ? 'done' : ''],
    ['history', claim.priorRefunds + ' refunds in 30 days', claim.priorRefunds >= 2 ? 'warn' : ''],
  ]
  $('claim').replaceChildren(...rows.map(([k, v, cls]) => {
    const li = document.createElement('li')
    li.append(el('span', 'k', k), el('span', 'v' + (cls ? ' ' + cls : ''), v))
    return li
  }))
  if ($('needs')) $('needs').textContent = needs ? 'needs ' + needs : 'evidence complete'
}

const ruleRows = new Map()
if ($('rules'))
for (const rule of window.BYO.rules) {
  const row = document.createElement('li')
  row.title = rule.pattern
  const words = document.createElement('span')
  words.className = 'r-words'
  words.textContent = rule.words
  const does = document.createElement('span')
  does.className = 'r-does'
  does.textContent = rule.does
  row.append(words, does)
  $('rules').append(row)
  ruleRows.set(rule.name, row)
}
showMode(window.BYO.mode, window.BYO.model)
showClaim(window.BYO.claim, window.BYO.needs)

let ruleTimer
function flagRule(name) {
  clearTimeout(ruleTimer)
  for (const row of ruleRows.values()) row.classList.remove('hit')
  const row = ruleRows.get(name)
  if (!row) return
  row.classList.add('hit')
  ruleTimer = setTimeout(() => row.classList.remove('hit'), 5000)
}

// --- the feed ---
const rows = new Map()

function el(tag, className, text) {
  const node = document.createElement(tag)
  if (className) node.className = className
  if (text !== undefined) node.textContent = text
  return node
}

function card(event) {
  const waiting = event.phase === 'asked'
  const row = el('article', 'card' + (waiting ? ' waiting' : ''))

  const said = el('p', 'said', event.said || 'the call opened')
  const meta = el('div', 'meta')
  const tag = el('span', 'tag' + (event.rule === 'gateway error' ? ' bad' : ''))
  tag.textContent = waiting
    ? 'thinking'
    : event.mode === 'model'
      ? event.model
      : event.rule
  const timing = el('span', 'timing')
  timing.textContent = waiting
    ? ''
    : event.mode === 'model'
      ? (event.ttft ? Math.round(event.ttft) + ' ms to first token' : '') +
        ' · ' + Math.round(event.ms) + ' ms'
      : event.ms.toFixed(2) + ' ms'
  meta.append(tag, timing)

  const reply = el('p', 'reply', waiting ? '' : event.text || 'said nothing')

  const wire = el('details', 'wire')
  const summary = el('summary', null, (event.messages ?? []).length + ' messages in')
  const pre = el('pre', null, JSON.stringify(
    { request: { model: event.model, stream: event.streamed, messages: event.messages ?? [] }, response: event.text },
    null,
    2
  ))
  wire.append(summary, pre)

  row.append(meta, said, reply, wire)
  return row
}

function toolCard(event) {
  const row = el('article', 'card tool')
  const meta = el('div', 'meta')
  meta.append(
    el('span', 'tag', event.name + ' · keypad'),
    el('span', 'timing' + (event.result.status === 'approved' ? ' good' : ' bad'), event.result.status)
  )
  const said = el('p', 'said', 'card ' + event.masked + '   expiry ' + event.expiry +
    (event.amount ? '   $' + event.amount : ''))
  const reply = el('p', 'reply', 'Digits came from the keypad. The model never saw them.')
  row.append(meta, said, reply)
  return row
}

new EventSource('/events').onmessage = ({ data }) => {
  const event = JSON.parse(data)

  if (event.type === 'mode') return showMode(event.mode, event.model)
  if (event.type === 'claim') return showClaim(event.claim, event.needs)
  if (event.type === 'ask') return ask(event)
  if (event.type === 'review') return showAnswers(event.review, event.needs)
  if (event.type === 'usecase') return showAnswers(event.review, event.needs)
  if (event.type === 'signal') return signal(event.event, event.status)
  if (event.type === 'clear') {
    rows.clear()
    feed?.replaceChildren()
    document.getElementById('talk')?.replaceChildren()
    $('count').textContent = '0'
    busy(false)
    return
  }
  if (event.type === 'photo') {
    const talk = document.getElementById('talk')
    if (talk) {
      const shot = document.createElement('div')
      shot.className = 'bubble you shot'
      const img = document.createElement('img')
      img.src = event.image
      img.alt = ''
      shot.append(img)
      talk.append(shot)
      talk.scrollTop = talk.scrollHeight
    }
    if (!$('feed')) return
    feed.querySelector('.empty')?.remove()
    const row = el('article', 'card photo')
    const meta = el('div', 'meta')
    meta.append(el('span', 'tag', 'photo ' + event.index), el('span', 'timing', 'from the rider'))
    const img = document.createElement('img')
    img.src = event.image
    img.alt = ''
    row.append(meta, img, el('p', 'reply', event.verdict))
    feed.prepend(row)
    return
  }
  if (event.type === 'tool') {
    keypadLit()
    if (!feed) return
    feed.prepend(toolCard(event))
    return
  }
  if (event.type !== 'turn') return

  if ($('count')) $('count').textContent = event.turns
  feed?.querySelector('.empty')?.remove()
  busy(event.phase === 'asked')
  if (event.phase === 'answered' && event.mode === 'rules') flagRule(event.rule)

  if (!feed) return
  const existing = rows.get(event.id)
  const next = card(event)
  if (existing) existing.replaceWith(next)
  else {
    feed.prepend(next)
    while (feed.children.length > 30) feed.lastChild.remove()
  }
  rows.set(event.id, next)
}
}




// One page: the caller's side on the left, the endpoint's side on the right,
// and the parts of the call across the top. Two screens made it look like two
// systems, which is the opposite of the point.
const onePage = () => `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>Assembly Eats · your LLM endpoint</title>
<style>
  :root {
    --bg:#fdfcf8; --surface:#fff; --alt:#f5f3eb; --line:#e3e0d6; --line-strong:#cfcbbc;
    --ink:#1d1b16; --ink-2:#55534d; --ink-3:#8f8d87;
    --accent:#3923c7; --accent-soft:#f0eefb; --good:#01762f; --bad:#d92d20;
    --mono:"Modern Gothic Mono","JetBrains Mono",ui-monospace,monospace;
    --body:"UN 11ST",system-ui,-apple-system,sans-serif;
  }
  *,*::before,*::after { box-sizing:border-box; margin:0; padding:0; }
  /* A display rule on a class beats the attribute, so say it once, loudly:
     hidden means hidden. Without this the camera sits there through a phone
     call that has no camera in it. */
  [hidden] { display:none !important; }
  body { font-family:var(--body); font-size:15px; line-height:1.5; color:var(--ink-2);
         background:var(--bg); padding:22px 22px 36px; }
  main { max-width:1320px; margin:0 auto; }

  header { display:flex; align-items:center; gap:16px; padding-bottom:14px;
           border-bottom:1px solid var(--line); }
  h1 { font-family:"Oceanic Text",Georgia,serif; font-size:23px; font-weight:400;
       letter-spacing:-.7px; color:var(--ink); }
  .lede { flex:1; min-width:0; font-size:13px; color:var(--ink-3); }
  .mode { height:30px; padding:0 12px; border:0; background:var(--surface); font-family:var(--mono);
          font-size:11px; letter-spacing:.6px; color:var(--ink-3); cursor:pointer; }
  .switch { display:flex; align-items:center; gap:6px; font-family:var(--mono); font-size:11px;
            color:var(--ink-3); }
  .switch select { height:30px; padding:0 4px; font-family:var(--mono); font-size:11px;
                   color:var(--ink-2); background:var(--surface); border:1px solid var(--line-strong);
                   border-radius:6px; }
  #clear { height:30px; padding:0 12px; border:1px solid var(--line-strong); border-radius:6px;
           background:var(--surface); font-family:var(--mono); font-size:11px; letter-spacing:.8px;
           text-transform:uppercase; color:var(--ink-2); cursor:pointer; }

  /* the parts of a call, lit by the session's own events */
  /* One path, left to right, with interruption hanging off voice activity:
     it is not a stage, it is what that same signal means while the agent is
     mid-sentence. */
  .pipeline { display:grid; align-items:center; column-gap:8px;
              grid-template-columns:1fr 14px 1fr 14px 1fr 14px 1fr 14px 1fr;
              margin:20px 0 4px; }
  .part { grid-row:1; min-width:0; padding:11px 8px; border:1.5px solid var(--line);
          border-radius:12px; background:var(--surface); text-align:center; opacity:.5;
          transition:opacity .15s,border-color .15s,background .15s,box-shadow .15s,transform .15s; }
  .arrow { grid-row:1; height:2px; background:var(--line-strong); position:relative; }
  .arrow::after { content:""; position:absolute; right:-1px; top:-4px;
                  border-left:6px solid var(--line-strong);
                  border-top:4px solid transparent; border-bottom:4px solid transparent; }
  /* Under voice activity, joined to it, and dark until it can do anything. */
  .branch { grid-column:1; grid-row:2; margin-top:14px; position:relative;
            border-style:dashed; opacity:.28; }
  .branch::before { content:""; position:absolute; top:-14px; left:50%; width:1.5px; height:14px;
                    background:var(--line-strong); }
  .branch.armed { opacity:.95; border-color:var(--accent); border-style:dashed;
                  animation:breathe 1.8s ease-out infinite; }
  .branch.armed b { color:var(--accent); }
  /* The line from voice activity runs while the branch can fire, and is a
     dead grey stub the rest of the time. Nothing else on the page says
     "this path is live right now" as quickly. */
  .branch.armed::before { background:repeating-linear-gradient(180deg,var(--accent) 0 4px,
                          transparent 4px 8px); background-size:1.5px 8px;
                          animation:flow .45s linear infinite; }
  @keyframes flow { to { background-position:0 8px; } }
  @keyframes breathe { 0%,100% { box-shadow:0 0 0 0 rgba(57,35,199,.16); }
                       55% { box-shadow:0 0 0 6px rgba(57,35,199,0); } }
  @keyframes fired { 0% { transform:scale(1); } 35% { transform:scale(1.05); }
                     100% { transform:scale(1); } }
  .part b { display:block; font-size:12.5px; font-weight:500; color:var(--ink); }
  .part span { display:block; margin-top:2px; font-family:var(--mono); font-size:10px;
               letter-spacing:.4px; color:var(--ink-3); }
  .part.mine { border-color:var(--line-strong); background:var(--alt); opacity:.75;
               cursor:pointer; }
  .part.mine:hover { border-color:var(--accent); opacity:1; }
  .part.mine b { color:var(--accent); }
  .part.on { opacity:1; border-color:var(--accent); background:var(--accent-soft);
             box-shadow:0 4px 14px rgba(57,35,199,.12); transform:translateY(-2px); }
  /* Detected: speech arrived mid-reply, and whether it interrupted is not
     known yet. Confirmed: the reply came back saying it was cut off. */
  .branch.detected { opacity:1; border-style:solid; border-color:var(--accent);
                     background:var(--accent-soft); animation:fired .35s ease-out; }
  .branch.confirmed { opacity:1; border-style:solid; border-color:var(--good);
                      background:#f1f8f3; animation:fired .35s ease-out; }
  .branch.confirmed b { color:var(--good); }
  .branch.on b { color:var(--bad); }
  .lastevent { text-align:center; font-family:var(--mono); font-size:11px; color:var(--ink-3);
               margin-bottom:18px; }

  .controls { display:flex; align-items:center; gap:10px; margin-bottom:14px; }
  .pick { display:inline-flex; border:1px solid var(--line-strong); border-radius:8px; overflow:hidden; }
  .opt { height:30px; padding:0 12px; border:0; background:var(--surface); font-family:var(--mono);
         font-size:11px; letter-spacing:.4px; color:var(--ink-3); cursor:pointer; }
  .opt + .opt { border-left:1px solid var(--line); }
  .opt.on { background:var(--accent); color:#fff; }
  .controls #tune { margin-left:auto; }
  #tune { height:30px; padding:0 12px; border:1px solid var(--line-strong); border-radius:6px;
          background:var(--surface); font-family:var(--mono); font-size:11px; letter-spacing:.8px;
          text-transform:uppercase; color:var(--ink-2); cursor:pointer; }
  #tune:hover { color:var(--accent); border-color:var(--accent); }

  .drawer { margin-bottom:16px; padding:18px 20px; border:1.5px solid var(--accent);
            border-radius:16px; background:var(--surface); }
  .drawer-top { display:flex; align-items:flex-start; gap:12px; margin-bottom:12px; }
  .drawer-top h2 { font-size:15px; font-weight:600; color:var(--ink); }
  .drawer-top p { font-size:12.5px; color:var(--ink-3); }
  #tune-close { margin-left:auto; height:28px; padding:0 10px; border:1px solid var(--line-strong);
                border-radius:6px; background:var(--surface); font-family:var(--mono); font-size:11px;
                color:var(--ink-3); cursor:pointer; }
  .drawer-body { display:grid; grid-template-columns:minmax(0,1fr) minmax(0,320px); gap:16px; }
  @media (max-width:900px) { .drawer-body { grid-template-columns:minmax(0,1fr); } }
  #config { width:100%; min-height:300px; padding:12px; border:1px solid var(--line-strong);
            border-radius:10px; font-family:var(--mono); font-size:12px; line-height:1.55;
            color:var(--ink); background:var(--bg); resize:vertical; }
  #config:focus { outline:none; border-color:var(--accent); box-shadow:0 0 0 3px var(--accent-soft); }
  .fields h3 { font-size:12px; font-weight:600; color:var(--ink); margin-bottom:6px; }
  .fields ul { list-style:none; max-height:300px; overflow-y:auto; }
  .fields li { padding:5px 0; border-top:1px solid var(--line); font-size:12px; color:var(--ink-3); }
  .fields li:first-child { border-top:0; }
  .fields code { font-family:var(--mono); font-size:11.5px; color:var(--accent); }
  .drawer-foot { display:flex; align-items:center; gap:10px; margin-top:14px; }
  .drawer-foot .ghost { width:auto; padding:0 14px; }
  #tune-note { flex:1; font-family:var(--mono); font-size:11px; color:var(--ink-3); }

  .cols { display:grid; grid-template-columns:minmax(0,1fr) minmax(0,420px); gap:18px;
          align-items:start; }
  .pane { padding:18px 20px; border:1px solid var(--line); border-radius:16px;
          background:var(--surface); box-shadow:0 1px 2px rgba(29,27,22,.04); }
  /* Not the one answering: still readable, clearly not yours to fill in. */
  .pane.off { opacity:.5; }
  .pane.off .composer, .pane.off .write, .pane.off .canned { pointer-events:none; }
  .offline { margin-top:6px; font-size:13px; line-height:1.5; color:var(--ink-3); }
  .pane-top { display:flex; align-items:flex-start; gap:12px; margin-bottom:12px; }
  .pane-top h2 { font-size:15px; font-weight:600; color:var(--ink); }
  .pane-top p { font-size:12.5px; color:var(--ink-3); }
  .pane-top .state { display:flex; align-items:center; gap:6px; margin-left:auto; padding:4px 10px;
                     border-radius:100px; background:var(--alt); font-family:var(--mono);
                     font-size:11px; color:var(--ink-3); white-space:nowrap; }
  .pane-top .state::before { content:""; width:6px; height:6px; border-radius:50%;
                             background:currentColor; }
  .pane-top .state.live { color:var(--good); background:#f1f8f3; }
  .pane-top .state.connecting { color:var(--accent); background:var(--accent-soft); }
  .pane-top .state.error { color:var(--bad); background:#fdf0ef; }
  .pane-top .state.live::before { animation:breathe 1.8s ease-out infinite; }
  .foot { display:flex; align-items:center; gap:12px; margin-top:12px; }
  .dial { font-family:var(--mono); font-size:15px; color:var(--accent); }
  .answers { list-style:none; margin-top:12px; }
  .answers li { display:flex; gap:10px; padding:7px 0; border-top:1px solid var(--line); font-size:13px; }
  .answers li:first-child { border-top:0; }
  .answers .k { flex:0 0 120px; font-family:var(--mono); font-size:11px; color:var(--ink-3); }
  .answers .v { color:var(--ink); }
  .answers .v.none { color:var(--ink-3); }
  @media (max-width:820px) { .cols { grid-template-columns:minmax(0,1fr); } }

  .head { display:flex; align-items:baseline; gap:10px; margin-bottom:10px; }
  .head h3 { font-size:13px; font-weight:500; color:var(--ink); }
  .head span { font-family:var(--mono); font-size:11px; color:var(--ink-3); margin-left:auto; }
  .head span#needs { color:var(--accent); }

  /* --- the caller's side --- */
  .app { display:flex; flex-direction:column; gap:12px; }
  .order { padding:14px 16px; border-radius:14px; background:var(--surface); border:1px solid var(--line); }
  .order h2 { font-size:16px; font-weight:600; color:var(--ink); }
  .order p { margin-top:2px; font-size:13px; color:var(--ink-3); }
  .order .state { float:right; font-family:var(--mono); font-size:11px; color:var(--ink-3); }
  .order .state.live { color:var(--good); }
  .order .state.error { color:var(--bad); }
  .order .state.connecting { color:var(--accent); }
  .answered { display:flex; border:1px solid var(--line-strong); border-radius:10px;
              overflow:hidden; }
  .who-answers { flex:1; height:32px; border:0; background:var(--surface); font-family:var(--mono);
                 font-size:11px; letter-spacing:.5px; color:var(--ink-3); cursor:pointer; }
  .who-answers + .who-answers { border-left:1px solid var(--line); }
  .who-answers.on { background:var(--accent); color:#fff; }
  .primary { min-width:160px; height:46px; letter-spacing:.2px;
             box-shadow:0 6px 16px rgba(57,35,199,.18); border:0; border-radius:12px; background:var(--accent);
                  color:#fff; font-size:15px; font-weight:500; cursor:pointer; }
  .primary:disabled { opacity:.35; cursor:default; }
  .primary.live { background:var(--bad); }
  .mute { width:auto; padding:0 16px; }
  .mute.on { border-color:var(--bad); color:var(--bad); background:#fdf0ef; }
  .ghost { width:100%; height:38px; border:1px solid var(--line); border-radius:12px;
                background:var(--surface); color:var(--accent); font-size:14px; cursor:pointer; }
  #talk { display:flex; flex-direction:column; gap:8px; min-height:150px; max-height:38vh;
          overflow-y:auto; padding:2px; }
  #talk:empty::before { content:"Press call support and say what went wrong."; font-size:13.5px;
                        color:var(--ink-3); }
  .bubble { max-width:86%; padding:10px 13px; border-radius:16px; font-size:14.5px;
            line-height:1.45; animation:rise .18s ease-out; }
  @keyframes rise { from { opacity:0; transform:translateY(4px); } }
  .bubble.you { align-self:flex-end; background:var(--accent); color:#fff; border-bottom-right-radius:4px; }
  .bubble.you.faint { opacity:.5; }
  .bubble.agent { align-self:flex-start; background:var(--alt); color:var(--ink);
                  border:1px solid var(--line); border-bottom-left-radius:4px; }
  .bubble.shot { padding:4px; }
  .bubble.shot img { display:block; width:150px; border-radius:10px; }
  .shots { padding:12px 14px; border-radius:14px; background:var(--surface); border:1px solid var(--line);
           display:flex; flex-direction:column; gap:9px; }
  .shots.wanted { border-color:var(--accent); box-shadow:0 0 0 3px var(--accent-soft); }
  .shots h3 { font-size:13px; font-weight:600; color:var(--ink); }
  .shots .help { font-size:12.5px; color:var(--ink-3); }
  #wanted { font-size:12.5px; color:var(--accent); }
  #wanted:empty { display:none; }
  #camera[hidden] { display:none; }
  #cam { width:100%; aspect-ratio:4/3; object-fit:cover; border-radius:10px; background:#000; }
  #sent { display:flex; gap:6px; flex-wrap:wrap; }
  .thumb { width:46px; height:46px; object-fit:cover; border-radius:7px; border:1px solid var(--line); }
  #shot-note { font-family:var(--mono); font-size:11px; color:var(--accent); }
  #shot-note[hidden] { display:none; }

  /* --- your side --- */
  .composer { margin-bottom:12px; padding:13px 15px; border:1.5px solid var(--accent);
              border-radius:12px; background:var(--accent-soft); }
  .composer[hidden] { display:none; }
  .heard { font-size:15px; color:var(--ink); }
  .canned { display:flex; flex-wrap:wrap; gap:6px; margin:9px 0; }
  .canned-line { height:28px; padding:0 12px; border:1px solid var(--line-strong);
                 border-radius:100px; background:var(--surface); font-size:12.5px;
                 color:var(--ink-2); cursor:pointer; transition:border-color .15s,color .15s; }
  .canned-line:hover { border-color:var(--accent); color:var(--accent); }
  .write { display:flex; gap:8px; }
  .write input { flex:1; height:42px; padding:0 14px; border:1px solid var(--line-strong);
                 border-radius:10px; font-family:inherit; font-size:14.5px; color:var(--ink);
                 background:var(--surface); }
  .write input:focus { outline:none; border-color:var(--accent);
                       box-shadow:0 0 0 3px var(--accent-soft); }
  .write button { border-radius:10px; height:42px; }
  .write button { height:38px; padding:0 16px; background:var(--accent); color:#fff; border:0;
                  border-radius:8px; font-size:13px; cursor:pointer; }

  #feed { display:flex; flex-direction:column; gap:9px; }
  .empty { font-size:13px; color:var(--ink-3); }
  .card { padding:12px 14px; border:1px solid var(--line); border-radius:12px; background:var(--surface); }
  .card.waiting { border-color:var(--accent); background:var(--accent-soft); }
  .card.tool { border-color:var(--line-strong); background:var(--alt); }
  .card.photo img { display:block; width:100%; max-height:200px; object-fit:cover; border-radius:8px;
                    margin:4px 0 8px; }
  .meta { display:flex; align-items:baseline; gap:10px; margin-bottom:5px; }
  .tag { font-family:var(--mono); font-size:11px; letter-spacing:.8px; text-transform:uppercase;
         color:var(--accent); }
  .tag.bad { color:var(--bad); }
  .timing { margin-left:auto; font-family:var(--mono); font-size:11px; color:var(--ink-3); }
  .timing.good { color:var(--good); }
  .timing.bad { color:var(--bad); }
  .said { font-size:15px; color:var(--ink); }
  .card.tool .said { font-family:var(--mono); font-size:13px; }
  .reply { margin-top:4px; font-size:14px; color:var(--ink-2); }
  .card.waiting .reply::after { content:"…"; color:var(--accent); }
  .wire { margin-top:9px; }
  .wire summary { font-family:var(--mono); font-size:11px; color:var(--ink-3); cursor:pointer; }
  .wire pre { margin-top:8px; padding:10px; max-height:260px; overflow:auto; background:var(--alt);
              border-radius:8px; font-family:var(--mono); font-size:11px; line-height:1.55;
              color:var(--ink-2); white-space:pre-wrap; word-break:break-word; }

  aside section { margin-bottom:18px; }
  .claim { list-style:none; }
  .claim li { display:flex; align-items:baseline; gap:8px; padding:5px 0; border-top:1px solid var(--line);
              font-size:12.5px; }
  .claim li:first-child { border-top:0; }
  .claim .k { flex:0 0 88px; font-family:var(--mono); font-size:10.5px; color:var(--ink-3); }
  .claim .v { color:var(--ink); }
  .claim .v.warn { color:var(--bad); }
  .claim .v.done { color:var(--good); }
  ol { list-style:none; counter-reset:rule; }
  ol li { counter-increment:rule; padding:6px 0 6px 22px; position:relative; border-top:1px solid var(--line); }
  ol li::before { content:counter(rule); position:absolute; left:0; top:7px; font-family:var(--mono);
                  font-size:10px; color:var(--ink-3); }
  ol li:first-child { border-top:0; }
  .r-words { display:block; font-size:12.5px; color:var(--ink); }
  .r-does { display:block; margin-top:2px; font-size:11.5px; color:var(--ink-3);
            display:-webkit-box; -webkit-line-clamp:2; -webkit-box-orient:vertical; overflow:hidden; }
  ol li.hit { background:var(--accent-soft); border-radius:8px; }
</style>
</head>
<body>
<main>
  <header>
    <h1>Assembly Eats</h1>
    <p class="lede">The call, and the endpoint answering it. Nothing between them is ours.</p>
  </header>

  <div class="pipeline">
    <div class="part" id="c-vad"><b>Voice activity</b><span>you started talking</span></div>
    <i class="arrow"></i>
    <div class="part" id="c-stt"><b>Transcription</b><span>words as they come</span></div>
    <i class="arrow"></i>
    <div class="part" id="c-turn"><b>Turn detection</b><span>you have finished</span></div>
    <i class="arrow"></i>
    <div class="part mine" id="c-thinker"><b>Your endpoint</b><span id="thinker-sub">simulating in-house thinker</span></div>
    <i class="arrow"></i>
    <div class="part" id="c-tts"><b>Speech</b><span>saying it back</span></div>
    <div class="part branch" id="c-barge"><b>Interruption detection</b><span id="barge-sub">only while it speaks</span></div>
  </div>
  <p class="lastevent"><span id="lastevent">waiting for a call</span></p>

  <div class="controls">
    <span class="pick">
      <button class="opt on" id="use-claim">food claim · web</button>
      <button class="opt" id="use-review">ride review · phone</button>
    </span>

    <button id="tune">Tune the agent</button>
    <button id="clear">Clear</button>
  </div>

  <div class="drawer" id="drawer" hidden>
    <div class="drawer-top">
      <div><h2>The agent, as the API stores it</h2>
      <p>Edit and apply, then call again. Everything else on this page stays as it is.</p></div>
      <button id="tune-close">Close</button>
    </div>
    <div class="drawer-body">
      <textarea id="config" spellcheck="false"></textarea>
      <div class="fields"><h3>Everything POST /v1/agents takes</h3><ul id="fields"></ul></div>
    </div>
    <div class="drawer-foot">
      <span id="tune-note"></span>
      <button class="ghost" id="tune-reset">Reset</button>
      <button class="primary" id="tune-apply">Apply and publish</button>
    </div>
  </div>

  <div class="cols">
    <section class="pane">
      <div class="pane-top">
        <div>
          <h2 id="context-title">Sunrise Tacos · order 4821</h2>
          <p id="context-line">$32.40 · delivered 18 minutes ago</p>
        </div>
        <span class="state idle" id="state">not connected</span>
      </div>
      <div id="talk"></div>
      <div class="foot">
        <button class="primary" id="call">Call support</button>
        <button class="ghost mute" id="mute" hidden>Mute mic</button>
        <span class="dial" id="dial" hidden></span>
      </div>
      <div class="shots" id="shots" hidden>
        <p id="wanted"></p>
        <div id="camera" hidden><video id="cam" autoplay playsinline muted></video></div>
        <button class="ghost" id="open-cam">Open camera</button>
            <button class="primary" id="shoot" hidden disabled>Take photo</button>
        <div id="sent"></div>
        <p id="shot-note" hidden></p>
      </div>
    </section>

    <section class="pane" id="reply-pane">
      <div class="pane-top"><div><h2>Your reply</h2><p id="asked-line">nothing waiting</p></div></div>
      <p class="offline" id="reply-off" hidden>AssemblyAI is answering this call. Nothing reaches your endpoint,
         so there is nothing here to write.</p>
      <div class="composer" id="composer" hidden>
        <div class="canned" id="canned"></div>
        <div class="write">
          <input id="reply" placeholder="type what the agent should say" autocomplete="off">
          <button id="say">Say it</button>
        </div>
      </div>
      <ul class="answers" id="answers" hidden></ul>
    </section>
  </div>
</main>
<script>
  window.APP = ${JSON.stringify({ agent: AGENT_ID, managed: MANAGED_ID, number: REVIEW_NUMBER, review: REVIEW_ID }).replace(/</g, '\\u003c')}
  window.BYO = ${JSON.stringify({ mode: MODE, model: MODEL, delay: DELAY, rules: ruleView(), claim, needs: outstanding() }).replace(/</g, '\\u003c')}
</script>
<script>(${riderApp.toString()})();</script>
<script>(${clientApp.toString()})();</script>
</body>
</html>`

// --- tunnel ----------------------------------------------------------------
// A quick tunnel needs no account and dies with this process. Anyone with the
// URL can talk to the endpoint while it is up, which is why it answers with
// canned strings and holds nothing worth taking.
function openTunnel() {
  return new Promise((resolve) => {
    let child
    try {
      child = spawn('cloudflared', ['tunnel', '--url', `http://127.0.0.1:${PORT}`], {
        stdio: ['ignore', 'pipe', 'pipe'],
      })
    } catch {
      resolve('')
      return
    }
    const done = setTimeout(() => resolve(''), 20_000)
    const look = (data) => {
      const found = String(data).match(/https:\/\/[a-z0-9-]+\.trycloudflare\.com/)
      if (found) {
        clearTimeout(done)
        resolve(found[0])
      }
    }
    child.stdout.on('data', look)
    child.stderr.on('data', look)
    child.on('error', () => {
      clearTimeout(done)
      resolve('')
    })
    process.on('exit', () => child.kill())
  })
}

// cloudflared prints the URL several seconds before its edge will serve it.
// Publishing an agent against a URL that is still answering 502 is how a
// demo starts badly, so wait for the endpoint to answer as itself.
async function tunnelReady(url, tries = 20) {
  for (let i = 0; i < tries; i++) {
    try {
      const res = await fetch(`${url}/health`, { signal: AbortSignal.timeout(3000) })
      if (res.ok) return true
    } catch {}
    await new Promise((wait) => setTimeout(wait, 1000))
  }
  console.warn('The tunnel is not answering yet. The first reply may fail.')
  return false
}

server.listen(PORT, async () => {
  console.log(`Rules: ${RULES.length}, no model. Watch them fire: http://localhost:${PORT}`)

  // BYO_TUNNEL=off runs the endpoint locally, for testing it with curl or for
  // putting your own tunnel in front. Set BYO_LLM_URL yourself in that case
  // and the agent still gets published.
  TUNNEL = process.env.BYO_TUNNEL === 'off' ? '' : await openTunnel()
  // A live tunnel wins. BYO_LLM_URL is either what the last run wrote or
  // your own endpoint when the tunnel is off, and letting it shadow the
  // tunnel that is actually up publishes a dead URL on every run but the
  // first, which fails as silence on a phone call.
  const base = TUNNEL ? `${TUNNEL}/v1` : process.env.BYO_LLM_URL || ''
  if (!base) {
    console.error(`\nNo tunnel, so the endpoint is local only on http://localhost:${PORT}/v1.`)
    console.error('The agent calls base_url from AssemblyAI\'s servers and cannot reach')
    console.error('localhost. Install one with: brew install cloudflared\n')
    return
  }
  if (TUNNEL) await tunnelReady(TUNNEL)
  console.log(`Endpoint: ${base}`)

  // The URL is new every run, so the agent file takes it as a ${VAR} and the
  // values are saved for the browser deployment to pick up.
  process.env.BYO_LLM_URL = base
  process.env.BYO_LLM_KEY = TOKEN
  saveEnv('BYO_LLM_URL', base)
  saveEnv('BYO_LLM_KEY', TOKEN)

  try {
    const agent = readAgent(AGENT_FILE, { fatal: false })
    // AssemblyAI checks that base_url and every tool URL resolve before it
    // will store them, and a tunnel hostname takes up to a minute to reach
    // public DNS. Publishing once and giving up leaves the agent pointing at
    // the last run's dead tunnel, which fails as silence on a call rather
    // than as an error here.
    let published
    for (let attempt = 1; attempt <= 10; attempt++) {
      try {
        published = await publishAgent(agent, { name: AGENT_FILE, reuseByName: true })
        break
      } catch (error) {
        if (attempt === 10 || !/does not resolve/.test(error.message)) throw error
        console.log(`Waiting for DNS to catch up with the tunnel (${attempt}/10)`)
        await pause(6000)
      }
    }
    const { id, created } = published
    AGENT_ID = id
    NUMBER = await findNumber(id)
    console.log(`${created ? 'Created' : 'Updated'} "${agent.name}": ${id}`)
    if (NUMBER) console.log(`Call it: ${NUMBER}`)

    try {
      const ride = readAgent('ride-review', { fatal: false })
      const out = await publishAgent(ride, { name: 'ride-review', reuseByName: true })
      REVIEW_ID = out.id
      console.log(`Also published "${ride.name}": ${out.id}`)
      const ridetwin = readAgent('ride-review-managed', { fatal: false })
      const twinOut = await publishAgent(ridetwin, { name: 'ride-review-managed', reuseByName: true })
      REVIEW_MANAGED_ID = twinOut.id
      console.log(`Also published "${ridetwin.name}": ${twinOut.id}`)
      REVIEW_NUMBER = await bindNumber(out.id)
      if (REVIEW_NUMBER) console.log(`Ride review answers on: ${REVIEW_NUMBER}`)
      else console.log('No number bound to the ride review agent')
    } catch (error) {
      console.error('Could not publish the ride review: ' + error.message)
    }

    try {
      const twin = readAgent('food-claim-managed', { fatal: false })
      const out = await publishAgent(twin, { name: 'food-claim-managed', reuseByName: true })
      MANAGED_ID = out.id
      console.log(`Also published "${twin.name}": ${out.id}`)
    } catch (error) {
      console.error('Could not publish the managed twin: ' + error.message)
    }
    console.log(`\nTalk to it: npm start, then pick ${AGENT_FILE} in the page.`)
  } catch (error) {
    console.error(`Could not publish agents/${AGENT_FILE}.jsonc: ${error.message}`)
  }
})
