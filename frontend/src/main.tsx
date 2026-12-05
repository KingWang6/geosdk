import React, { useEffect, useMemo, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { basicSetup } from 'codemirror'
import { EditorState } from '@codemirror/state'
import { EditorView } from '@codemirror/view'
import { python } from '@codemirror/lang-python'
import { ReactFlow, Background, Controls, Position, type Edge, type Node } from '@xyflow/react'
import Map from 'ol/Map.js'
import View from 'ol/View.js'
import ImageLayer from 'ol/layer/Image.js'
import VectorLayer from 'ol/layer/Vector.js'
import ImageStatic from 'ol/source/ImageStatic.js'
import VectorSource from 'ol/source/Vector.js'
import GeoJSON from 'ol/format/GeoJSON.js'
import { Fill, Stroke, Style } from 'ol/style.js'
import { getCenter } from 'ol/extent.js'
import { Activity, ArrowDownRight, ArrowRight, Check, CircleAlert, Clock3, Code2, Copy, Database, Download, Expand, FileCode2, Layers3, Map as MapIcon, Play, RotateCw, ScanSearch, Sparkles, Workflow, X } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import { Card } from '@/components/ui/card'
import { Dialog, DialogContent } from '@/components/ui/dialog'
import { graphSvg } from './graph-svg'
import type { GeoError, Graph, Preview, Resource, Run } from './types'
import 'ol/ol.css'
import '@xyflow/react/dist/style.css'
import './simple.css'

async function api<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(path, init)
  } catch {
    throw new Error('GeoSDK backend is unavailable. Start the backend and retry.')
  }
  const raw = await response.text()
  let body: Record<string, any> | undefined
  if (raw.trim()) {
    try { body = JSON.parse(raw) }
    catch { /* A proxy or static server may return HTML instead of API JSON. */ }
  }
  if (!response.ok) {
    throw new Error(body?.error?.message || body?.detail?.[0]?.msg ||
      (response.status === 404 ? 'GeoSDK API was not found. Open the page through the GeoSDK service or Vite.' :
        'GeoSDK backend is unavailable. Start the backend and retry.'))
  }
  if (body === undefined) throw new Error('GeoSDK API returned no JSON. Check that the backend is running.')
  return body as T
}

function shortOp(operator: string) { return operator.split(':')[1]?.replaceAll('.', ' · ') || operator }
function resourceDetail(resource: Resource) { return resource.type === 'Raster' ? `${resource.raster?.bands.length || 0} bands · ${resource.raster?.crs || 'CRS unknown'}` : `${resource.vector?.geometry_types.join(', ') || 'Vector'} · ${resource.vector?.crs || 'CRS unknown'}` }

function ProgramView({source}: {source:string|null}) {
  const mount = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!mount.current || !source) return
    const view = new EditorView({
      state: EditorState.create({doc:source, extensions:[basicSetup, python(), EditorView.editable.of(false), EditorView.lineWrapping]}),
      parent:mount.current,
    })
    return () => view.destroy()
  }, [source])
  return source ? <div ref={mount} className="code-mirror"/> : <div className="empty-state">No program</div>
}

function graphElements(graph: Graph): {nodes:Node[];edges:Edge[]} {
  const depths:Record<string,number> = {}
  for (const n of graph.nodes) depths[n.id] = Math.max(0,...Object.values(n.inputs).map(input => (depths[input.ref] ?? -1)+1))
  const rows:Record<number,number> = {}
  const nodes:Node[] = graph.nodes.map(n => {
    const level = depths[n.id]
    const row = rows[level] || 0
    rows[level] = row+1
    return {id:n.id, position:{x:level*245,y:row*105}, data:{label:<div className="flow-node"><small>{n.id} · {n.output_type}</small><strong>{shortOp(n.operator)}</strong></div>}, draggable:false, sourcePosition:Position.Right, targetPosition:Position.Left}
  })
  const edges:Edge[] = graph.nodes.flatMap(n => Object.entries(n.inputs).map(([key,input]) => ({id:`${input.ref}-${n.id}-${key}`,source:input.ref,target:n.id,label:key,animated:false})))
  return {nodes,edges}
}

function MapResult({preview}: {preview:Preview}) {
  const target = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!target.current || preview.type === 'Table') return
    let layer: ImageLayer<ImageStatic> | VectorLayer<VectorSource>
    let extent: number[]
    if (preview.type === 'Raster') {
      extent = preview.extent
      layer = new ImageLayer({source:new ImageStatic({url:preview.image,imageExtent:extent,projection:'EPSG:3857'})})
    } else {
      const features = new GeoJSON().readFeatures(preview.geojson, {dataProjection:'EPSG:4326',featureProjection:'EPSG:3857'})
      const source = new VectorSource({features})
      layer = new VectorLayer({source,style:new Style({fill:new Fill({color:'rgba(27,137,137,.28)'}),stroke:new Stroke({color:'#166a72',width:2})})})
      extent = source.getExtent() ?? [0, 0, 1, 1]
    }
    const map = new Map({target:target.current,layers:[layer],view:new View({center:getCenter(extent),zoom:5}),controls:[]})
    if (extent.every(Number.isFinite)) map.getView().fit(extent,{padding:[24,24,24,24],maxZoom:24,duration:0})
    return () => map.setTarget(undefined)
  }, [preview])
  if (preview.type === 'Table') return <div className="table-wrap"><table><thead><tr>{Object.keys(preview.rows[0] || {}).map(k=><th key={k}>{k}</th>)}</tr></thead><tbody>{preview.rows.slice(0,100).map((row,i)=><tr key={i}>{Object.values(row).map((v,j)=><td key={j}>{v == null ? '—' : String(v)}</td>)}</tr>)}</tbody></table></div>
  return <><div className="map-target" ref={target}/>{preview.type === 'Raster' && <div className="map-legend"><span>{preview.band}</span><div className="legend-gradient"/><span>{preview.range[0].toFixed(2)} — {preview.range[1].toFixed(2)}</span></div>}</>
}

function App() {
  const [resources,setResources] = useState<Resource[]>([])
  const [health,setHealth] = useState<{llm_configured:boolean}|null>(null)
  const [loadError,setLoadError] = useState('')
  const [reloadKey,setReloadKey] = useState(0)
  const [task,setTask] = useState('')
  const [run,setRun] = useState<Run|null>(null)
  const [preview,setPreview] = useState<Preview|null>(null)
  const [previewError,setPreviewError] = useState('')
  const [selectedResource,setSelectedResource] = useState<Resource|null>(null)
  const [resourceError,setResourceError] = useState('')
  const [selectedOutput,setSelectedOutput] = useState<string|null>(null)
  const [graphOpen,setGraphOpen] = useState(false)
  const [mapOpen,setMapOpen] = useState(false)
  const [submitting,setSubmitting] = useState(false)
  const [submitError,setSubmitError] = useState('')
  const [startedAt,setStartedAt] = useState<number|null>(null)
  const [clock,setClock] = useState(Date.now())
  useEffect(() => {
    Promise.all([api<Resource[]>('/v1/resources'),api<{llm_configured:boolean}>('/health')])
      .then(([r,h]) => {setResources(r);setHealth(h);setLoadError('')})
      .catch(e=>setLoadError(String(e.message)))
  },[reloadKey])
  useEffect(() => {
    if (!run || run.status === 'completed' || run.status === 'failed') return
    const timer = window.setInterval(() => api<Run>(`/v1/studio/runs/${run.id}`).then(setRun).catch(e=>setSubmitError(e.message)),1000)
    return () => window.clearInterval(timer)
  },[run?.id,run?.status])
  useEffect(() => {
    if (!submitting && (!run || run.status === 'completed' || run.status === 'failed')) return
    const timer = window.setInterval(() => setClock(Date.now()),1000)
    return () => window.clearInterval(timer)
  },[submitting,run?.id,run?.status])
  const outputName = run?.result ? selectedOutput || Object.keys(run.result.outputs)[0] : undefined
  useEffect(() => {
    if (!run?.job_id || !outputName || run.status !== 'completed') return
    setPreview(null)
    api<Preview>(`/v1/jobs/${run.job_id}/outputs/${encodeURIComponent(outputName)}/preview`)
      .then(p=>{setPreview(p);setPreviewError('')}).catch(e=>setPreviewError(e.message))
  },[run?.job_id,run?.status,outputName])
  const flow = useMemo(() => run?.graph ? graphElements(run.graph) : null,[run?.graph])
  const output = outputName ? run?.result?.outputs[outputName] : undefined
  const repairCount = run ? Math.max(0,(run.attempt || run.attempts.length)-1) : 0
  async function openResource(resource:Resource) {
    setSelectedResource(resource);setResourceError('')
    try { setSelectedResource(await api<Resource>(`/v1/studio/resources/${encodeURIComponent(resource.id)}`)) }
    catch(e) { setResourceError(e instanceof Error ? e.message : String(e)) }
  }
  async function submit() {
    if (!task.trim()) return
    setStartedAt(Date.now());setClock(Date.now())
    setSubmitting(true);setSubmitError('');setPreview(null);setPreviewError('');setRun(null);setSelectedOutput(null)
    try { setRun(await api<Run>('/v1/studio/runs',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({task:task.trim()})})) }
    catch(e) {setSubmitError(e instanceof Error ? e.message : String(e))}
    finally {setSubmitting(false)}
  }
  const statusText = submitting ? 'Submitting' : run ? ({generating:'Generating',validating:'Validating',executing:'Executing',completed:'Completed',failed:'Failed'}[run.status]) : submitError ? 'Failed' : 'Ready'
  const activeRun = submitting || !!run && !['completed','failed'].includes(run.status)
  const elapsedSeconds = startedAt === null ? null : Math.max(0,Math.floor((clock-startedAt)/1000))
  const lastAttemptError = run?.attempts.slice().reverse().find(a=>a.error)?.error
  const statusError = submitError || (run?.status === 'failed' ? `${run.error?.code || 'ERROR'}: ${run.error?.message || 'Task failed'}` : '')
  const statusDetail = statusError || (activeRun && lastAttemptError ? `Repairing after ${lastAttemptError.code}: ${lastAttemptError.message}` : '')
  function downloadGraph() {
    if (!run?.graph) return
    const blob = new Blob([graphSvg(run.graph)], {type:'image/svg+xml;charset=utf-8'})
    const url = URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = `geosdk-graph-${run.id.slice(0,8)}.svg`
    document.body.appendChild(link)
    link.click()
    link.remove()
    window.setTimeout(() => URL.revokeObjectURL(url), 1000)
  }
  return <div className="app-shell">
    <header className="topbar"><h1>GeoSDK Studio</h1><div className="top-spacer"/><Badge className="connection">{health?.llm_configured?"LLM configured":"LLM unavailable"}</Badge></header>
    {loadError && <div className="banner error"><CircleAlert size={15}/><span>{loadError}</span><Button variant="outline" size="sm" onClick={()=>setReloadKey(key=>key+1)}>Retry</Button></div>}
    <main className="studio-grid">
      <aside className="catalog-column"><div className="column-heading"><h2>Data Catalog</h2><span>{resources.length}</span></div><div className="catalog-list">{resources.map(r=><button className="resource-card" key={r.id} onClick={()=>openResource(r)}><span className={'resource-icon '+(r.type==='Raster'?'raster':'vector')}>{r.type==='Raster'?<Layers3 size={18}/>:<MapIcon size={18}/>}</span><span className="resource-text"><strong>{r.title || r.id}</strong><small>{r.id}</small><em>{resourceDetail(r)}</em></span></button>)}{!loadError&&resources.length===0&&<p className="muted">No resources registered.</p>}</div></aside>
      <section className="center-column"><Card className="task-card"><div className="panel-header"><div className="panel-title"><h2>Natural Language Task</h2></div></div><label htmlFor="task" className="sr-only">Natural language GIS analysis request</label><textarea id="task" value={task} onChange={e=>{setTask(e.target.value);setSubmitError('')}} placeholder="Enter a GIS analysis task…"/><div className="task-footer">
        {(submitting || run || submitError) && <div className="task-progress" role="status" aria-live="polite" title={statusDetail || undefined}>
          <span className={'run-indicator '+(activeRun?'running':statusText.toLowerCase())}/>
          <strong>{statusText}</strong>
          {elapsedSeconds !== null && <span className="status-meta" aria-hidden="true">{elapsedSeconds}s</span>}
          {run && <span className="status-meta">· {activeRun ? `Attempt ${run.attempt || 1}` : `Repairs ${repairCount}`}</span>}
          {statusDetail && <span className="status-error">{statusDetail}</span>}
        </div>}
        <Button onClick={submit} disabled={!!loadError||submitting||!!run&&!['completed','failed'].includes(run.status)||!task.trim()}>{submitting?'Submitting…':'Generate & Execute'}</Button>
      </div></Card>
      <Card className="program-card"><div className="panel-header"><div className="panel-title"><h2>Generated GeoSDK Program</h2></div><div className="panel-actions">{run?.source&&<Button variant="ghost" size="sm" onClick={()=>navigator.clipboard.writeText(run.source!)} title="Copy source"><Copy size={15}/> Copy</Button>}</div></div><div className="program-meta"><span>GeoSDK / Python</span><span>{run?.source?`${run.source.split('\n').length} lines`:'—'}</span></div><ProgramView source={run?.source||null}/><div className="program-footer">{run?.graph?<span className="validation passed"><Check size={16}/> Validated</span>:run?.status==='failed'&&run.source?<span className="validation failed"><CircleAlert size={16}/> Validation failed</span>:<span className="validation pending"><Clock3 size={16}/> Pending</span>}<span>{run?.graph_sha256?`Graph ${run.graph_sha256.slice(0,10)}…`:'No graph yet'}</span></div></Card></section>
      <section className="result-column"><Card className="result-card"><div className="panel-header"><div className="panel-title"><h2>Analysis Result</h2></div><Button variant="ghost" size="icon" title="Expand result" disabled={!preview} onClick={()=>setMapOpen(true)}><Expand size={17}/></Button></div>{run?.result && Object.keys(run.result.outputs).length>1 && <div className="output-switch">{Object.keys(run.result.outputs).map(name=><button key={name} className={name===outputName?"active":""} onClick={()=>setSelectedOutput(name)}>{name}</button>)}</div>}<div className="result-content">{preview?<MapResult preview={preview}/>:<div className="empty-result"><strong>{previewError?'Preview unavailable':run?.status==='completed'?'Preparing preview':'No result'}</strong></div>}</div><div className="result-footer">{output?<><span className="result-type"><span className="status-dot"/>{output.type} · {outputName}</span><a href={`/v1/jobs/${run?.job_id}/outputs/${encodeURIComponent(outputName!)}`} download><Download size={15}/> Download output</a></>:null}</div></Card><Card className="graph-card"><div className="panel-header"><div className="panel-title"><h2>Computational Graph</h2></div><Button variant="ghost" size="icon" title="View full DAG" disabled={!run?.graph} onClick={()=>setGraphOpen(true)}><Expand size={17}/></Button></div>{run?.graph?<><div className="graph-preview">{run.graph.nodes.slice(0,4).map((n,i)=><React.Fragment key={n.id}>{i>0&&<ArrowRight size={14}/>}<span>{shortOp(n.operator)}</span></React.Fragment>)}{run.graph.nodes.length>4&&<span>+{run.graph.nodes.length-4}</span>}</div><div className="graph-footer"><span>{run.graph.nodes.length} real nodes · {flow?.edges.length||0} dependencies</span><button onClick={()=>setGraphOpen(true)}>Full DAG </button></div></>:<div className="graph-empty"><span>No graph</span></div>}</Card></section>
    </main>
    <Dialog open={!!selectedResource} onOpenChange={o=>!o&&setSelectedResource(null)}><DialogContent title="Resource metadata"><div className="detail-list">{selectedResource&&<><div><span>Resource ID</span><strong>{selectedResource.id}</strong></div><div><span>Type</span><strong>{selectedResource.type}</strong></div><div><span>Revision</span><strong>{selectedResource.revision}</strong></div><div><span>Spatial extent</span><strong>{selectedResource.bounds ? selectedResource.bounds.map(n=>n.toFixed(3)).join(", ") : resourceError || "Loading…"}</strong></div><div><span>CRS</span><strong>{selectedResource.raster?.crs||selectedResource.vector?.crs||'Unknown'}</strong></div>{selectedResource.raster&&<><div><span>Bands</span><strong>{selectedResource.raster.bands.join(', ')}</strong></div><div><span>Dimensions</span><strong>{selectedResource.raster.width} × {selectedResource.raster.height}</strong></div></>}{selectedResource.vector&&<><div><span>Geometry</span><strong>{selectedResource.vector.geometry_types.join(', ')}</strong></div><div><span>Fields</span><strong>{selectedResource.vector.fields.join(', ')}</strong></div></>}</>}</div></DialogContent></Dialog>
    <Dialog open={graphOpen} onOpenChange={setGraphOpen}><DialogContent title="Computational Graph · Actual DAG" wide actions={<Button variant="outline" size="sm" className="graph-download" disabled={!run?.graph} onClick={downloadGraph}><Download size={15}/> Download SVG</Button>}><div className="full-graph">{flow&&<ReactFlow nodes={flow.nodes} edges={flow.edges} fitView nodesDraggable={false} nodesConnectable={false} elementsSelectable={true} proOptions={{hideAttribution:true}}><Background color="#d8e4e2" gap={18}/><Controls showInteractive={false}/></ReactFlow>}</div></DialogContent></Dialog>
    <Dialog open={mapOpen} onOpenChange={setMapOpen}><DialogContent title="Analysis Result · Published Output" wide><div className="expanded-map">{preview&&<MapResult preview={preview}/>}</div></DialogContent></Dialog>
  </div>
}

createRoot(document.getElementById('root')!).render(<React.StrictMode><App/></React.StrictMode>)
