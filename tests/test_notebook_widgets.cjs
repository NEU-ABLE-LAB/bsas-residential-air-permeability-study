/* Run with node --test tests/test_notebook_widgets.cjs (no npm dependencies). */
const assert = require("node:assert/strict")
const { readFileSync } = require("node:fs")
const { test } = require("node:test")
const { runInNewContext } = require("node:vm")
const source = readFileSync(`${__dirname}/../docs/javascripts/notebook.js`, "utf8")

function notebook() {
  const root = {
    dataset: {},
    isConnected: true,
    containers: [],
    messages: [],
    prepend(message) { this.messages.push(message) },
  }
  const tag = {
    textContent: JSON.stringify({ model_id: "table" }),
    before(container) { root.containers.push(container) },
  }
  root.querySelector = selector => selector.includes("widget-state")
    ? { textContent: JSON.stringify({ state: {} }) } : tag
  root.querySelectorAll = () => [tag]
  return root
}

function harness(options = {}) {
  const scripts = []
  const managers = []
  const errors = []
  let callback
  let current = null
  class HTMLManager {
    constructor() {
      this.views = []
      this.cleared = 0
      managers.push(this)
    }
    async set_state() {
      if (options.stateReady) await options.stateReady
      return options.missingModel ? [] : [{ model_id: "table" }]
    }
    async create_view() {
      const view = { removed: 0, remove() { this.removed++ } }
      this.views.push(view)
      return view
    }
    async display_view(view, container) { container.view = view }
    clear_state() { this.cleared++ }
  }
  const window = {}
  const requirejs = (names, resolve) => resolve({ HTMLManager, requireLoader() {} })
  if (options.existingRequire) window.requirejs = requirejs
  const document = {
    querySelector: () => current,
    createElement: () => ({ setAttribute() {} }),
    head: {
      appendChild(script) {
        scripts.push(script)
        queueMicrotask(() => {
          if (options.loadFailure) {
            script.onerror()
            return
          }
          window.requirejs = requirejs
          script.onload()
        })
      },
    },
  }
  runInNewContext(source, {
    window, document,
    document$: { subscribe(fn) { callback = fn } },
    console: { error(...args) { errors.push(args) } },
  })
  return {
    scripts, managers, errors,
    navigate(root) {
      if (current && current !== root) current.isConnected = false
      current = root
      callback()
    },
    async settle() {
      // Drain promises created by dependency loading, state, and view creation.
      await new Promise(resolve => setImmediate(resolve))
    },
  }
}

test("initial load renders once and ignores pages without widgets", async () => {
  const h = harness()
  h.navigate(null)
  await h.settle()
  assert.equal(h.scripts.length, 0)
  const root = notebook()
  h.navigate(root)
  await h.settle()
  h.navigate(root)
  await h.settle()
  assert.equal(root.dataset.widgets, "ready")
  assert.equal(root.containers.length, 1)
  assert.equal(h.managers.length, 1)
  assert.equal(h.scripts.length, 2)
  assert.ok(h.scripts[1].src.endsWith("/dist/libembed-amd.js"))
})

test("instant navigation disposes views and reuses loaded dependencies", async () => {
  const h = harness({ existingRequire: true })
  const first = notebook()
  h.navigate(first)
  await h.settle()
  h.navigate(null)
  assert.equal(h.managers[0].views[0].removed, 1)
  assert.equal(h.managers[0].cleared, 1)
  const second = notebook()
  h.navigate(second)
  await h.settle()
  assert.equal(second.dataset.widgets, "ready")
  assert.equal(second.containers.length, 1)
  assert.equal(h.managers.length, 2)
  assert.equal(h.scripts.length, 1)
})

test("navigation during state loading cannot insert stale widgets", async () => {
  let release
  const stateReady = new Promise(resolve => { release = resolve })
  const h = harness({ stateReady })
  const root = notebook()
  h.navigate(root)
  await h.settle()
  h.navigate(null)
  release()
  await h.settle()
  assert.equal(root.containers.length, 0)
  assert.equal(h.managers[0].views.length, 0)
  assert.ok(h.managers[0].cleared > 0)
  assert.equal(h.errors.length, 0)
})

for (const options of [{ loadFailure: true }, { missingModel: true }]) {
  test(`widget failure shows an error: ${JSON.stringify(options)}`, async () => {
    const h = harness(options)
    const root = notebook()
    h.navigate(root)
    await h.settle()
    assert.equal(root.dataset.widgets, "error")
    assert.equal(root.messages.length, 1)
    assert.match(root.messages[0].textContent, /could not load/)
    assert.equal(h.errors.length, 1)
  })
}
