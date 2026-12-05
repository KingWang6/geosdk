import type { Graph } from './types'

const NODE_WIDTH = 240
const NODE_HEIGHT = 86
const LEVEL_SPACING = 330
const ROW_SPACING = 130
const MARGIN = 36

type Point = { x: number; y: number }

function escapeXml(value: string): string {
  return value.replace(/[&<>"']/g, character => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&apos;',
  })[character]!)
}

export function layoutGraph(graph: Graph): Record<string, Point> {
  const nodes = new Map(graph.nodes.map(node => [node.id, node]))
  const depths = new Map<string, number>()
  const visiting = new Set<string>()

  function depth(id: string): number {
    if (depths.has(id)) return depths.get(id)!
    const node = nodes.get(id)
    if (!node || visiting.has(id)) throw new Error('Invalid computational graph')
    visiting.add(id)
    const level = Math.max(0, ...Object.values(node.inputs).map(input => depth(input.ref) + 1))
    visiting.delete(id)
    depths.set(id, level)
    return level
  }

  const rows: Record<number, number> = {}
  return Object.fromEntries(graph.nodes.map(node => {
    const level = depth(node.id)
    const row = rows[level] || 0
    rows[level] = row + 1
    return [node.id, { x: MARGIN + level * LEVEL_SPACING, y: MARGIN + row * ROW_SPACING }]
  }))
}

export function graphSvg(graph: Graph): string {
  const positions = layoutGraph(graph)
  const points = Object.values(positions)
  const width = Math.max(600, ...points.map(point => point.x + NODE_WIDTH + MARGIN))
  const height = Math.max(180, ...points.map(point => point.y + NODE_HEIGHT + MARGIN))
  const outputNames = new Map<string, string[]>()
  for (const [name, output] of Object.entries(graph.outputs)) {
    outputNames.set(output.ref, [...(outputNames.get(output.ref) || []), name])
  }

  const edges = graph.nodes.flatMap(node => {
    const target = positions[node.id]
    const inputs = Object.entries(node.inputs)
    return inputs.map(([name, input], index) => {
      const source = positions[input.ref]
      const startX = source.x + NODE_WIDTH
      const startY = source.y + NODE_HEIGHT / 2
      const endX = target.x
      const endY = target.y + NODE_HEIGHT * (index + 1) / (inputs.length + 1)
      const bendX = (startX + endX) / 2
      const labelY = (startY + endY) / 2 - 7
      return `<path d="M ${startX} ${startY} C ${bendX} ${startY}, ${bendX} ${endY}, ${endX} ${endY}" fill="none" stroke="#78838d" stroke-width="1.6" marker-end="url(#arrow)"/><text x="${bendX}" y="${labelY}" text-anchor="middle" font-size="11" fill="#5a6570" stroke="#fff" stroke-width="4" paint-order="stroke">${escapeXml(name)}</text>`
    })
  }).join('')

  const boxes = graph.nodes.map(node => {
    const point = positions[node.id]
    const outputs = outputNames.get(node.id)
    const label = node.operator.split(':')[1]?.replaceAll('.', ' · ') || node.operator
    return `<g><rect x="${point.x}" y="${point.y}" width="${NODE_WIDTH}" height="${NODE_HEIGHT}" rx="4" fill="#fff" stroke="${outputs ? '#334155' : '#a5adb5'}" stroke-width="${outputs ? '2' : '1.3'}"/><text x="${point.x + 12}" y="${point.y + 25}" font-size="14" font-weight="600" fill="#1f2937">${escapeXml(label)}</text><text x="${point.x + 12}" y="${point.y + 48}" font-size="12" fill="#586474">${escapeXml(node.id)} · ${escapeXml(node.output_type)}</text>${outputs ? `<text x="${point.x + 12}" y="${point.y + 70}" font-size="11" fill="#334155">Output: ${escapeXml(outputs.join(', '))}</text>` : ''}</g>`
  }).join('')

  return `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" role="img" aria-label="GeoSDK computational graph"><title>GeoSDK computational graph</title><desc>Operation dependencies and published outputs from the validated GeoSDK graph.</desc><defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#78838d"/></marker></defs><rect width="100%" height="100%" fill="#fff"/><g font-family="Arial, Microsoft YaHei, sans-serif">${edges}${boxes}</g></svg>`
}
