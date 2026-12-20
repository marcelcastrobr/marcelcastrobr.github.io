(() => {
  const root = document.querySelector('#explorer')
  const input = root.querySelector('input')
  const buttons = root.querySelectorAll('[data-topic]')
  const entries = [...root.querySelectorAll('.entry')]
  const reset = root.querySelector('#reset-results')
  let topic = 'All'

  function update() {
    const terms = input.value.trim().toLowerCase().split(/\s+/)
    let count = 0
    for (const entry of entries) {
      const text = (entry.textContent + ' ' + entry.dataset.tags + ' ' + entry.pathname).toLowerCase()
      entry.hidden = (topic !== 'All' && topic !== entry.dataset.group)
        || !terms.every(term => text.includes(term))
      if (!entry.hidden) count++
    }
    for (const button of buttons) {
      button.setAttribute('aria-pressed', String(button.dataset.topic === topic))
    }
    root.querySelector('[role=status]').textContent = count + (count === 1 ? ' article' : ' articles')
    root.querySelector('#featured').hidden = topic !== 'All' || !!terms[0]
    reset.hidden = count !== 0
  }

  input.addEventListener('input', update)
  for (const button of buttons) {
    button.addEventListener('click', () => {
      topic = button.dataset.topic === topic ? 'All' : button.dataset.topic
      update()
    })
  }
  reset.addEventListener('click', () => {
    input.value = ''
    topic = 'All'
    update()
    input.focus()
  })
  update()
})()
