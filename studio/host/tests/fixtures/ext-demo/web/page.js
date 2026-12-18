export default {
  render(host, ctx) {
    host.textContent = `demo page:${ctx.query.tag ?? ''}`
  },
}