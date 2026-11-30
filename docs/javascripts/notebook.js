/* Hydrate saved widgets on both full page loads and instant navigation. */
(() => {
  const cdn = "https://cdn.jsdelivr.net/npm/"
  const managerUrl = `${cdn}@jupyter-widgets/html-manager@1.0.14/dist/libembed-amd.js`
  let dependencies
  let active

  function loadScript(src) {
    return new Promise((resolve, reject) => {
      const script = document.createElement("script")
      script.src = src
      script.setAttribute("data-jupyter-widgets-cdn", cdn)
      script.setAttribute("data-jupyter-widgets-cdn-only", "")
      script.onload = resolve
      script.onerror = () => reject(new Error(`Could not load ${src}`))
      document.head.appendChild(script)
    })
  }

  function loadDependencies() {
    if (!dependencies) {
      dependencies = (async () => {
        if (!window.requirejs) {
          await loadScript(`${cdn}requirejs@2.3.7/require.js`)
        }
        // libembed-amd defines the same modules as embed-amd, without its
        // automatic page scan, so navigation cannot create duplicate views.
        await loadScript(managerUrl)
        return new Promise((resolve, reject) => {
          window.requirejs(["@jupyter-widgets/html-manager"], resolve, reject)
        })
      })()
    }
    return dependencies
  }

  function dispose(session) {
    session.cancelled = true
    for (const view of session.views) view.remove()
    session.views = []
    if (session.manager) session.manager.clear_state()
  }

  async function hydrate(session) {
    const { root } = session
    try {
      const { HTMLManager, requireLoader } = await loadDependencies()
      if (session.cancelled) return
      const manager = new HTMLManager({ loader: requireLoader })
      session.manager = manager
      const state = JSON.parse(root.querySelector(
        'script[type="application/vnd.jupyter.widget-state+json"]'
      ).textContent)
      const models = await manager.set_state(state)
      if (session.cancelled) {
        dispose(session)
        return
      }
      const byId = new Map(models.map(model => [model.model_id, model]))
      for (const tag of root.querySelectorAll(
        'script[type="application/vnd.jupyter.widget-view+json"]'
      )) {
        const spec = JSON.parse(tag.textContent)
        const model = byId.get(spec.model_id)
        if (!model) throw new Error(`Missing widget model ${spec.model_id}`)
        const view = await manager.create_view(model)
        session.views.push(view)
        if (session.cancelled) {
          dispose(session)
          return
        }
        const container = document.createElement("div")
        container.className = "widget-subarea"
        tag.before(container)
        await manager.display_view(view, container)
        if (session.cancelled) {
          dispose(session)
          return
        }
      }
      root.dataset.widgets = "ready"
    } catch (error) {
      dispose(session)
      if (!root.isConnected) return
      root.dataset.widgets = "error"
      const message = document.createElement("p")
      message.setAttribute("role", "alert")
      message.textContent = "Interactive results could not load. Reload this page to try again."
      root.prepend(message)
      console.error("Notebook widget initialization failed", error)
    }
  }

  document$.subscribe(() => {
    const root = document.querySelector(".notebook-content")
    if (active && active.root === root) return
    if (active) dispose(active)
    active = undefined
    if (!root || !root.querySelector(
      'script[type="application/vnd.jupyter.widget-view+json"]'
    )) return
    active = { root, manager: undefined, views: [], cancelled: false }
    root.dataset.widgets = "loading"
    void hydrate(active)
  })
})()
