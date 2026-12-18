export default [
  {
    name: 'ext_demo_tool',
    description: 'demo tool for loader fixtures',
    inputSchema: { type: 'object', properties: {} },
    run: async () => ({ ok: true, demo: true }),
  },
]