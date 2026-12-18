/**
 * 夹具扩展的画布节点登记模块：一枚自定义面节点（menu 进「加节点」菜单）+ 一枚运行腿。
 * 判据只读描述符与覆盖层形状；真渲染与真运行在 web 判据与真机里跑。
 */
export default [
  {
    type: 'demo-note',
    title: 'Demo note',
    w: 320,
    h: 200,
    css: 'fallback',
    body: 'custom',
    bar: null,
    menu: true,
    group: 'text',
    render(node) {
      const box = document.createElement('div')
      box.className = 'ns-canvas-ext-demo'
      box.textContent = `demo:${node.title}`
      return box
    },
    run(node) {
      node.metadata.demoRan = true
    },
  },
]