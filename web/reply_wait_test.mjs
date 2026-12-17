// Browser-side reply-wait lifecycle tests for web/index.html.
//
// The page has no build step and no JS test runner; this harness loads the
// embedded script into a Node vm with a minimal DOM/WebSocket/AudioContext
// stub and drives it the way a caller would: speech opens a turn, silence
// closes it, and the 10 s no-reply timer is stepped manually.
//
// Run: node --test web/reply_wait_test.mjs

import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { dirname, join } from 'node:path'
import vm from 'node:vm'

const here = dirname(fileURLToPath(import.meta.url))
const source = readFileSync(join(here, 'index.html'), 'utf8')
const match = source.match(/<script>([\s\S]*?)<\/script>/)
if (!match) throw new Error('index.html has no inline script')
const script = match[1]

function makeElement(tag) {
  const listeners = new Map()
  const attrs = {}
  return {
    tagName: tag,
    textContent: '',
    className: '',
    hidden: false,
    disabled: false,
    value: '',
    dataset: {},
    style: {},
    children: [],
    classList: { add() {}, remove() {} },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, [])
      listeners.get(type).push(fn)
    },
    dispatch(type, event) {
      for (const fn of listeners.get(type) || []) fn(event)
    },
    setAttribute(name, value) { attrs[name] = value },
    appendChild(child) { this.children.push(child); return child },
    replaceChildren(...kids) { this.children = kids },
    focus() {},
    select() {},
    play() { return Promise.resolve() },
    pause() {},
  }
}

function loadPage() {
  let now = 0
  let nextTimerId = 1
  const timers = new Map()
  const elements = new Map()
  const wsInstances = []
  const contexts = []
  const processors = []
  const microtasks = []

  function getElement(id) {
    if (!elements.has(id)) {
      const el = makeElement('div')
      el.id = id
      elements.set(id, el)
    }
    return elements.get(id)
  }

  class MockWebSocket {
    static OPEN = 1
    constructor(url) {
      this.url = url
      this.readyState = 0
      this.sent = []
      this.onopen = null
      this.onmessage = null
      this.onclose = null
      this.onerror = null
      wsInstances.push(this)
    }
    send(frame) {
      try { this.sent.push(JSON.parse(frame)) } catch { this.sent.push(frame) }
    }
    close() {
      this.readyState = 3
      if (this.onclose) this.onclose()
    }
  }

  class MockAudioContext {
    constructor() {
      this.sampleRate = 16000
      this.state = 'running'
      this.destination = {}
      contexts.push(this)
    }
    resume() { this.state = 'running'; return Promise.resolve() }
    createMediaStreamSource() { return { connect() {}, disconnect() {} } }
    createMediaStreamDestination() { return { stream: {} } }
    createGain() { return { gain: { value: 1 }, connect() {}, disconnect() {} } }
    createScriptProcessor(_size, inputChannels) {
      const node = { connect() {}, disconnect() {}, onaudioprocess: null }
      processors.push({ node, inputChannels })
      return node
    }
    addEventListener() {}
    close() { this.state = 'closed' }
  }

  class MockAudio {
    constructor() { this.srcObject = null; this.autoplay = false }
    setAttribute() {}
    play() { return Promise.resolve() }
    pause() {}
    addEventListener() {}
  }

  const storage = new Map()
  const localStorage = {
    getItem(key) { return storage.has(key) ? storage.get(key) : null },
    setItem(key, value) { storage.set(key, String(value)) },
    removeItem(key) { storage.delete(key) },
  }

  const document = {
    body: makeElement('body'),
    getElementById: getElement,
    createElement: makeElement,
  }

  class FakeDate extends Date {
    static now() { return now }
  }

  const context = {
    document,
    localStorage,
    location: { protocol: 'https:', host: 'example.test', pathname: '/', search: '', hash: '' },
    history: { replaceState() {} },
    navigator: {
      mediaDevices: {
        getUserMedia() { return Promise.resolve({ getTracks: () => [{ stop() {} }] }) },
      },
    },
    fetch() { return Promise.resolve({ ok: true, status: 200, json: async () => ({ providers: [], default: '' }) }) },
    WebSocket: MockWebSocket,
    AudioContext: MockAudioContext,
    Audio: MockAudio,
    performance: { now: () => now },
    URLSearchParams,
    btoa: globalThis.btoa,
    atob: globalThis.atob,
    Date: FakeDate,
    setTimeout(fn, ms) {
      const id = nextTimerId++
      timers.set(id, { fn, due: now + (ms || 0) })
      return id
    },
    clearTimeout(id) { timers.delete(id) },
  }
  vm.createContext(context)
  vm.runInContext(script, context)

  async function flush() {
    for (let i = 0; i < 12; i++) await Promise.resolve()
  }

  function advance(ms) {
    const target = now + ms
    for (;;) {
      let nextId = null
      let nextDue = Infinity
      for (const [id, timer] of timers) {
        if (timer.due <= target && timer.due < nextDue) {
          nextId = id
          nextDue = timer.due
        }
      }
      if (nextId === null) break
      const timer = timers.get(nextId)
      timers.delete(nextId)
      now = timer.due
      timer.fn()
    }
    now = target
  }

  function micProcessor() {
    const found = processors.find((p) => p.inputChannels === 1)
    assert.ok(found, 'the page created a microphone ScriptProcessor')
    return found.node
  }

  function feedMic(amplitude, frames = 1) {
    const node = micProcessor()
    assert.equal(typeof node.onaudioprocess, 'function', 'microphone handler is installed')
    for (let i = 0; i < frames; i++) {
      const samples = new Float32Array(320).fill(amplitude)
      node.onaudioprocess({ inputBuffer: { getChannelData: () => samples } })
    }
  }

  const callBtn = getElement('call')
  const statusEl = getElement('status')

  async function startCall() {
    callBtn.dispatch('click')
    await flush()
    const ws = wsInstances.at(-1)
    assert.ok(ws, 'startCall opened a WebSocket')
    ws.readyState = MockWebSocket.OPEN
    ws.onopen()
    await flush()
    ws.onmessage({ data: JSON.stringify({ setupComplete: true }) })
    await flush()
  }

  function openTurnWithSpeech() {
    feedMic(0.1, 3)
    assert.ok(wsInstances.at(-1).sent.some((f) => f.realtimeInput && f.realtimeInput.activityStart),
      'speech opens a turn')
  }

  function closeTurnWithSilence() {
    feedMic(0, 80)
    assert.ok(wsInstances.at(-1).sent.some((f) => f.realtimeInput && f.realtimeInput.activityEnd),
      '1.6 s of silence closes the turn')
  }

  return {
    flush,
    advance,
    feedMic,
    timerCount: () => timers.size,
    startCall,
    openTurnWithSpeech,
    closeTurnWithSilence,
    callBtn,
    statusEl,
    wsInstances,
  }
}

test('the no-reply timeout returns to idle so quiet speech opens a new turn', async () => {
  const h = loadPage()
  await h.flush()
  await h.startCall()

  h.openTurnWithSpeech()
  h.closeTurnWithSilence()
  assert.equal(h.statusEl.textContent, '思考中…')

  h.advance(10000)
  assert.equal(h.statusEl.textContent, '正在听…', 'the wait timeout resets the status')

  // Let the idle noise floor decay, then speak at a normal quiet level (0.02
  // RMS). While replyPending stayed set after the timeout, this path required
  // 0.03 RMS for 240 ms and the caller was ignored; as an idle turn it only
  // needs the normal onset gate.
  h.feedMic(0, 80)
  const ws = h.wsInstances.at(-1)
  const startsBefore = ws.sent.filter((f) => f.realtimeInput && f.realtimeInput.activityStart).length
  h.feedMic(0.02, 3)
  const startsAfter = ws.sent.filter((f) => f.realtimeInput && f.realtimeInput.activityStart).length
  assert.equal(startsAfter, startsBefore + 1, 'quiet speech after the timeout opens a new turn')
})

test('a reply starting before the timeout keeps its status past 10 s', async () => {
  const h = loadPage()
  await h.flush()
  await h.startCall()

  h.openTurnWithSpeech()
  h.closeTurnWithSilence()
  h.advance(1000)
  const ws = h.wsInstances.at(-1)
  ws.onmessage({ data: JSON.stringify({
    serverContent: { modelTurn: { parts: [{ text: '好的' }] } },
  }) })
  assert.equal(h.statusEl.textContent, '对方说话中')

  h.advance(15000)
  assert.equal(h.statusEl.textContent, '对方说话中', 'the cancelled wait timer never fires')
})

test('hanging up clears the pending no-reply timer', async () => {
  const h = loadPage()
  await h.flush()
  await h.startCall()

  h.openTurnWithSpeech()
  h.closeTurnWithSilence()
  assert.equal(h.timerCount(), 1, 'closing a turn arms the 10 s wait')

  // A hung-up call has no reply left to wait for. The old timer must not stay
  // armed into the next call, where it would see inCall=true again.
  h.callBtn.dispatch('click')
  await h.flush()
  assert.equal(h.timerCount(), 0, 'endCall clears the wait timer')
  assert.equal(h.statusEl.textContent, '已挂断')

  await h.startCall()
  assert.equal(h.timerCount(), 0, 'a fresh call starts with no stale timer')
})
