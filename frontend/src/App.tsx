import React, { useEffect, useState } from 'react'
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  Brain,
  Check,
  CheckCircle2,
  Copy,
  Cpu,
  Database,
  Eye,
  Loader2,
  Search,
  ShieldCheck,
  Upload,
  X,
} from 'lucide-react'

type Tab = 'overview' | 'analyze' | 'datasets' | 'master'

interface ModelSummary {
  architecture: string
  backbone_architecture?: string
  dataset: string
  is_synthetic: boolean
  test_samples: number
  accuracy: number
  top5_accuracy?: number
  balanced_accuracy: number
  macro_f1: number
  ece: number
}

interface MasterModelInfo {
  master_model_name: string
  selected_architecture: string
  is_ensemble?: boolean
  num_classes?: number
  dataset: string
  is_synthetic?: boolean
  img_size?: number
  test_samples?: number
  test_accuracy: number
  test_top5_accuracy?: number
  test_balanced_accuracy?: number
  test_macro_f1: number
  test_ece?: number
  ood_energy_threshold_p95?: number
  model_size_mb: number
  sha256?: string
}

interface DatasetRow {
  dataset_id: string
  name: string
  official_source: string
  modality: string
  approx_images: string
  skin_tone_annotations: string
  license: string
  download_status: string
}

interface PredictionResult {
  valid: boolean
  model_available?: boolean
  model_name?: string
  known_classes_count?: number
  predicted_class?: string
  top_candidate?: string
  is_unknown?: boolean
  ood_score?: number
  confidence?: number
  uncertainty_entropy?: number
  abstained?: boolean
  abstention_reason?: string | null
  class_probabilities?: Record<string, number>
  gradcam_base64?: string | null
  visual_triage?: {
    band: string
    red_flags: string[]
    disclaimer: string
  }
  medical_info?: {
    disease: string
    summary: string
    when_to_see_doctor: string
    source: string
    source_url: string
  }
  review_queue?: {
    uuid: string
    status: string
    exif_stripped: boolean
  }
  quality?: {
    width: number
    height: number
    blur_score: number
    brightness: number
    quality_ok: boolean
    warnings: string[]
  }
  disclaimer: string
  message?: string
  error?: string
}

const DISCLAIMER =
  'DermaFair AI is an academic research and educational platform. Its predictions are experimental, may be inaccurate, and are not intended for diagnosis, treatment, or medical decision-making. Consult a qualified healthcare professional for medical concerns.'

export default function App() {
  const [tab, setTab] = useState<Tab>('overview')
  const [models, setModels] = useState<ModelSummary[]>([])
  const [masterModel, setMasterModel] = useState<MasterModelInfo | null>(null)
  const [selectedModel, setSelectedModel] = useState<string>(() => {
    const params = new URLSearchParams(window.location.search)
    return params.get('model') || ''
  })
  const [datasets, setDatasets] = useState<DatasetRow[]>([])
  const [datasetQuery, setDatasetQuery] = useState('')
  const [dragActive, setDragActive] = useState(false)
  const [copiedSha, setCopiedSha] = useState(false)

  const [apiLoading, setApiLoading] = useState(true)
  const [apiError, setApiError] = useState<string | null>(null)

  const [file, setFile] = useState<File | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [consentResearchReview, setConsentResearchReview] = useState(false)
  const [prediction, setPrediction] = useState<PredictionResult | null>(null)
  const [predictLoading, setPredictLoading] = useState(false)
  const [predictError, setPredictError] = useState<string | null>(null)

  useEffect(() => {
    let cancelled = false
    async function loadDashboard() {
      setApiLoading(true)
      setApiError(null)
      try {
        const [ovRes, mmRes, dsRes] = await Promise.all([
          fetch('/api/v1/overview'),
          fetch('/api/v1/master-model'),
          fetch('/api/v1/datasets'),
        ])
        if (!ovRes.ok || !mmRes.ok || !dsRes.ok) {
          throw new Error('One or more backend API endpoints returned an error.')
        }
        const [ov, mm, ds] = await Promise.all([
          ovRes.json(),
          mmRes.json(),
          dsRes.json(),
        ])
        if (cancelled) return
        setModels(ov.models ?? [])
        setMasterModel(mm.master_model ?? null)
        setSelectedModel((prev) => prev || mm.master_model?.master_model_name || '')
        setDatasets(ds.datasets ?? [])
      } catch {
        if (!cancelled) {
          setApiError(
            'Unable to reach the DermaFair AI backend API. If hosted on Render free tier, wait ~30s for cold start and refresh.',
          )
        }
      } finally {
        if (!cancelled) setApiLoading(false)
      }
    }
    loadDashboard()
    return () => {
      cancelled = true
    }
  }, [])

  const handleModelChange = (modelName: string) => {
    setSelectedModel(modelName)
    const url = new URL(window.location.href)
    if (modelName) {
      url.searchParams.set('model', modelName)
    } else {
      url.searchParams.delete('model')
    }
    window.history.replaceState(null, '', url.toString())
  }

  const selectFile = (f: File | null) => {
    setFile(f)
    setPrediction(null)
    setPredictError(null)
    setPreviewUrl(f ? URL.createObjectURL(f) : null)
  }

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    selectFile(e.target.files?.[0] ?? null)
  }

  const handleDrop = (e: React.DragEvent<HTMLLabelElement>) => {
    e.preventDefault()
    setDragActive(false)
    const f = e.dataTransfer.files?.[0] ?? null
    if (f) selectFile(f)
  }

  const activeDatasetKey = (masterModel?.dataset ?? 'scin').split(/[ (\s]/)[0].toLowerCase()
  const modelDatasets = datasets.filter(
    (d) =>
      d.dataset_id.toLowerCase().includes(activeDatasetKey) ||
      d.name.toLowerCase().includes(activeDatasetKey),
  )

  const filteredDatasets = modelDatasets.filter((d) => {
    const q = datasetQuery.trim().toLowerCase()
    if (!q) return true
    return (
      d.name.toLowerCase().includes(q) ||
      d.modality.toLowerCase().includes(q) ||
      d.license.toLowerCase().includes(q) ||
      d.download_status.toLowerCase().includes(q)
    )
  })

  const handlePredict = async () => {
    if (!file) return
    setPredictLoading(true)
    setPredictError(null)
    try {
      const form = new FormData()
      form.append('file', file)
      form.append('model_name', selectedModel || masterModel?.master_model_name || 'dermafair_master_96class_v3')
      form.append('consent_research_review', String(consentResearchReview))
      const res = await fetch('/api/v1/predict', { method: 'POST', body: form })
      const data = await res.json()
      if (!res.ok) {
        setPredictError(data.detail || 'Prediction request failed.')
      } else {
        setPrediction(data)
      }
    } catch {
      setPredictError(
        'Backend request failed or timed out. If the server is waking from cold start, please retry in 30 seconds.',
      )
    } finally {
      setPredictLoading(false)
    }
  }

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 bg-[radial-gradient(ellipse_at_top,_rgba(6,182,212,0.08),transparent_55%)]">
      {/* Medical Disclaimer Banner */}
      <div className="bg-amber-950/70 border-b border-amber-700/50 px-4 py-2 text-xs text-amber-200 flex items-center gap-2 justify-center text-center">
        <AlertTriangle className="w-4 h-4 shrink-0 text-amber-400" />
        <span>{DISCLAIMER}</span>
      </div>

      {/* Header */}
      <header className="sticky top-0 z-20 border-b border-slate-800/80 bg-slate-900/80 backdrop-blur-md">
        <div className="max-w-6xl mx-auto px-4 py-3.5 flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="p-2 rounded-xl bg-cyan-500/10 border border-cyan-500/20">
              <Brain className="w-6 h-6 text-cyan-400" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-lg font-semibold tracking-tight">DermaFair AI</h1>
                <span
                  className={`inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full text-[11px] font-medium border ${
                    apiError
                      ? 'bg-rose-500/10 border-rose-500/30 text-rose-300'
                      : apiLoading
                        ? 'bg-slate-800 border-slate-700 text-slate-300'
                        : 'bg-emerald-500/10 border-emerald-500/30 text-emerald-300'
                  }`}
                >
                  <span
                    className={`w-1.5 h-1.5 rounded-full ${
                      apiError ? 'bg-rose-400' : apiLoading ? 'bg-slate-400 animate-pulse' : 'bg-emerald-400'
                    }`}
                  />
                  {apiError ? 'Offline' : apiLoading ? 'Connecting' : `Live · ${masterModel?.num_classes ?? 5} classes`}
                </span>
              </div>
              <p className="text-xs text-slate-400">
                Multimodal Skin Disease Classification &amp; Fairness Intelligence (Research Prototype)
              </p>
            </div>
          </div>

          <nav className="flex flex-wrap gap-1.5 p-1 rounded-xl bg-slate-950/70 border border-slate-800/80" aria-label="Primary">
            {(
              [
                ['overview', 'Overview', Activity],
                ['analyze', 'Image Analysis', Upload],
                ['datasets', 'Datasets', Database],
                ['master', 'Master Model', Cpu],
              ] as const
            ).map(([id, label, Icon]) => (
              <button
                key={id}
                onClick={() => setTab(id)}
                className={`px-3 py-1.5 rounded-lg text-sm font-medium flex items-center gap-1.5 transition ${
                  tab === id
                    ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40 shadow-sm'
                    : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/70 border border-transparent'
                }`}
              >
                <Icon className="w-4 h-4" />
                {label}
              </button>
            ))}
          </nav>
        </div>
      </header>

      <main className="max-w-6xl mx-auto px-4 py-6 space-y-6">
        {apiError && (
          <div className="p-4 rounded-xl bg-rose-950/60 border border-rose-700/50 text-sm text-rose-200 flex items-center gap-2.5">
            <AlertTriangle className="w-4 h-4 shrink-0 text-rose-400" />
            <span>{apiError}</span>
          </div>
        )}

        {tab === 'overview' && (
          <section className="space-y-6">
            <div className="p-5 rounded-2xl bg-gradient-to-r from-slate-900 via-slate-900 to-cyan-950/30 border border-slate-800 flex flex-wrap items-center justify-between gap-4">
              <div className="space-y-1">
                <p className="text-xs font-medium uppercase tracking-wider text-cyan-400">
                  Zero-Cost Academic Research Platform
                </p>
                <h2 className="text-lg font-semibold text-slate-100">
                  Distilled Master Model &amp; Open-Set Abstention Pipeline
                </h2>
                <p className="text-xs text-slate-400 max-w-2xl">
                  Evaluates skin lesion uploads with quality checks, out-of-distribution abstention, visual severity triage, and cached NIH MedlinePlus educational summaries.
                </p>
              </div>
              <button
                onClick={() => setTab('analyze')}
                className="px-4 py-2.5 rounded-xl bg-cyan-600 hover:bg-cyan-500 text-sm font-medium text-white inline-flex items-center gap-2 transition shadow-lg shadow-cyan-950/50"
              >
                Analyze an Image
                <ArrowRight className="w-4 h-4" />
              </button>
            </div>

            <div className="grid md:grid-cols-3 gap-4">
              <div className="p-5 rounded-xl bg-slate-900/90 border border-slate-800 hover:border-slate-700 transition">
                <p className="text-xs text-slate-400 uppercase tracking-wider">Active Platform Model</p>
                <p className="text-lg font-bold mt-1.5 font-mono text-cyan-300 break-all">
                  {apiLoading ? 'Loading...' : masterModel?.master_model_name ?? 'Unavailable'}
                </p>
                <p className="text-xs text-slate-400 mt-1.5">
                  {masterModel
                    ? `${masterModel.selected_architecture} · ${masterModel.num_classes ?? '—'} classes · ${masterModel.model_size_mb} MB`
                    : 'Waiting for backend'}
                </p>
              </div>
              <div className="p-5 rounded-xl bg-slate-900/90 border border-slate-800 hover:border-slate-700 transition">
                <p className="text-xs text-slate-400 uppercase tracking-wider">Active Training Dataset</p>
                <p className="text-lg font-bold mt-1.5 font-mono text-emerald-300">
                  {apiLoading ? 'Loading...' : masterModel?.dataset ?? 'Unavailable'}
                </p>
                <p className="text-xs text-slate-400 mt-1.5">
                  {masterModel
                    ? `Top-1: ${(masterModel.test_accuracy * 100).toFixed(1)}% | Top-5: ${masterModel.test_top5_accuracy != null ? `${(masterModel.test_top5_accuracy * 100).toFixed(1)}%` : '—'}`
                    : '—'}
                </p>
              </div>
              <div className="p-5 rounded-xl bg-slate-900/90 border border-slate-800 hover:border-slate-700 transition">
                <p className="text-xs text-slate-400 uppercase tracking-wider">Active Model Datasets</p>
                <p className="text-2xl font-bold mt-1.5 text-slate-100">{apiLoading ? '—' : modelDatasets.length}</p>
                <p className="text-xs text-slate-400 mt-1.5">
                  Used by {masterModel?.master_model_name ?? 'dermafair_master_114_v1'}
                </p>
              </div>
            </div>

            <div className="p-5 rounded-xl bg-slate-900 border border-slate-800">
              <h2 className="text-base font-semibold mb-3">Evaluated Models (Held-Out Test Split)</h2>
              {apiLoading ? (
                <p className="text-sm text-slate-400">Loading model evaluation metrics...</p>
              ) : models.length === 0 ? (
                <p className="text-sm text-slate-400">No evaluation summary found.</p>
              ) : (
                <div className="overflow-x-auto">
                  <table className="w-full text-sm text-left">
                    <thead className="text-xs text-slate-400 border-b border-slate-800">
                      <tr>
                        <th className="py-2 pr-4">Model</th>
                        <th className="py-2 pr-4">Dataset</th>
                        <th className="py-2 pr-4">Top-1 Acc</th>
                        <th className="py-2 pr-4">Top-5 Acc</th>
                        <th className="py-2 pr-4">Balanced Acc</th>
                        <th className="py-2 pr-4">Macro F1</th>
                        <th className="py-2 pr-4">ECE</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800">
                      {models.map((m) => (
                        <tr key={m.architecture}>
                          <td className="py-2.5 pr-4 font-mono text-cyan-300">{m.architecture}</td>
                          <td className="py-2.5 pr-4">{m.dataset}</td>
                          <td className="py-2.5 pr-4">{(m.accuracy * 100).toFixed(1)}%</td>
                          <td className="py-2.5 pr-4">
                            {m.top5_accuracy != null ? `${(m.top5_accuracy * 100).toFixed(1)}%` : '—'}
                          </td>
                          <td className="py-2.5 pr-4">{(m.balanced_accuracy * 100).toFixed(1)}%</td>
                          <td className="py-2.5 pr-4">{(m.macro_f1 * 100).toFixed(1)}%</td>
                          <td className="py-2.5 pr-4">{m.ece.toFixed(4)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </section>
        )}

        {tab === 'analyze' && (
          <section className="grid md:grid-cols-2 gap-6">
            <div className="p-5 rounded-xl bg-slate-900 border border-slate-800 space-y-4">
              <h2 className="text-base font-semibold">Skin Image Analysis (Experimental)</h2>
              <div className="space-y-1.5">
                <label htmlFor="model-select" className="block text-xs text-slate-400">
                  Select Model (updates URL <span className="font-mono text-slate-300">?model=...</span>)
                </label>
                <select
                  id="model-select"
                  name="model_name"
                  value={selectedModel || masterModel?.master_model_name || ''}
                  onChange={(e) => handleModelChange(e.target.value)}
                  className="w-full px-3 py-2 rounded-lg bg-slate-950 border border-slate-700 text-xs font-mono text-cyan-300 focus:outline-none focus:border-cyan-500"
                >
                  {masterModel?.master_model_name && (
                    <option value={masterModel.master_model_name}>
                      {masterModel.master_model_name} (Active Deployed Master)
                    </option>
                  )}
                  {models
                    .filter((m) => m.architecture !== masterModel?.master_model_name)
                    .map((m) => (
                      <option key={m.architecture} value={m.architecture}>
                        {m.architecture} — {m.dataset}
                      </option>
                    ))}
                </select>
                <p className="text-[11px] text-slate-400">
                  Active checkpoint:{' '}
                  <span className="font-mono text-slate-300">
                    {masterModel?.selected_architecture ?? 'densenet121'}
                  </span>{' '}
                  ({masterModel?.num_classes ?? '—'} classes). Selecting an unstored benchmark falls back to the active master checkpoint.
                </p>
              </div>

              <div>
                <span className="block text-xs text-slate-400 mb-1.5">
                  Upload skin lesion image (JPG, JPEG, PNG, WebP, max 10 MB)
                </span>
                <label
                  htmlFor="lesion-upload"
                  onDragOver={(e) => {
                    e.preventDefault()
                    setDragActive(true)
                  }}
                  onDragLeave={() => setDragActive(false)}
                  onDrop={handleDrop}
                  className={`flex flex-col items-center justify-center p-5 rounded-xl border-2 border-dashed cursor-pointer transition text-center ${
                    dragActive
                      ? 'border-cyan-400 bg-cyan-950/30'
                      : 'border-slate-700 bg-slate-950/60 hover:border-cyan-500/60 hover:bg-slate-950'
                  }`}
                >
                  <Upload className="w-6 h-6 text-cyan-400 mb-2" />
                  <span className="text-sm font-medium text-slate-200">
                    Click to choose or drag &amp; drop an image
                  </span>
                  <span className="text-xs text-slate-400 mt-0.5">
                    JPG, JPEG, PNG, or WebP up to 10 MB
                  </span>
                  <input
                    id="lesion-upload"
                    name="file"
                    type="file"
                    accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp"
                    onChange={handleFileChange}
                    className="sr-only"
                  />
                </label>
              </div>

              {previewUrl && file && (
                <div className="flex items-center gap-3 p-3 rounded-xl bg-slate-950 border border-slate-800">
                  <img
                    src={previewUrl}
                    alt="Uploaded skin lesion preview"
                    className="w-20 h-20 object-cover rounded-lg border border-slate-700 shrink-0"
                  />
                  <div className="min-w-0 flex-1">
                    <p className="text-xs font-mono text-slate-200 truncate">{file.name}</p>
                    <p className="text-[11px] text-slate-400 mt-0.5">
                      {(file.size / 1024).toFixed(1)} KB · Ready for inference
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={() => selectFile(null)}
                    aria-label="Clear selected image"
                    className="p-1.5 rounded-lg text-slate-400 hover:text-slate-200 hover:bg-slate-800"
                  >
                    <X className="w-4 h-4" />
                  </button>
                </div>
              )}

              <label htmlFor="consent-research-review" className="flex items-start gap-2 text-xs text-slate-300 cursor-pointer">
                <input
                  id="consent-research-review"
                  name="consent_research_review"
                  type="checkbox"
                  checked={consentResearchReview}
                  onChange={(e) => setConsentResearchReview(e.target.checked)}
                  className="mt-0.5 rounded border-slate-700 bg-slate-950"
                />
                <span>
                  Opt in to anonymized research review (strips EXIF/GPS metadata; unchecked by default)
                </span>
              </label>

              <button
                onClick={handlePredict}
                disabled={!file || predictLoading}
                className="w-full justify-center px-4 py-2.5 rounded-xl bg-cyan-600 hover:bg-cyan-500 disabled:opacity-50 text-sm font-medium inline-flex items-center gap-2 transition"
              >
                {predictLoading && <Loader2 className="w-4 h-4 animate-spin" />}
                {predictLoading ? 'Running Experimental Analysis...' : 'Run Experimental Analysis'}
              </button>

              {predictError && (
                <div className="p-3 rounded-lg bg-rose-950/60 border border-rose-700/50 text-xs text-rose-300">
                  {predictError}
                </div>
              )}
            </div>

            <div className="p-5 rounded-xl bg-slate-900 border border-slate-800 space-y-4">
              <h2 className="text-base font-semibold flex items-center gap-2">
                <Eye className="w-4 h-4 text-cyan-400" />
                Prediction &amp; Reliability Explanation
              </h2>

              {!prediction ? (
                <div className="p-5 rounded-xl bg-slate-950/70 border border-slate-800/80 space-y-3 text-xs text-slate-400">
                  <p className="text-sm font-medium text-slate-300">Upload an image to run the pipeline:</p>
                  <ul className="space-y-1.5 list-disc list-inside">
                    <li>Image resolution, brightness &amp; blur quality check</li>
                    <li>Out-of-distribution (OOD) energy &amp; entropy abstention gate</li>
                    <li>Top differential class probabilities</li>
                    <li>Visual severity triage &amp; NIH MedlinePlus educational reference</li>
                  </ul>
                </div>
              ) : !prediction.model_available ? (
                <p className="text-sm text-amber-300">{prediction.message}</p>
              ) : (
                <div className="space-y-3 text-sm">
                  <div className="flex items-center justify-between p-3 rounded-lg bg-slate-950 border border-slate-800">
                    <span className="text-slate-400">Predicted Class</span>
                    <span className={`font-mono font-semibold ${prediction.is_unknown ? 'text-amber-300' : 'text-cyan-300'}`}>
                      {prediction.predicted_class}
                    </span>
                  </div>
                  {prediction.is_unknown && prediction.top_candidate && (
                    <div className="flex items-center justify-between p-2.5 rounded-lg bg-amber-950/40 border border-amber-700/40 text-xs text-amber-200">
                      <span>Closest Known Candidate ({prediction.known_classes_count} classes)</span>
                      <span className="font-mono">{prediction.top_candidate}</span>
                    </div>
                  )}
                  <div className="grid grid-cols-3 gap-3">
                    <div className="p-3 rounded-lg bg-slate-950 border border-slate-800">
                      <span className="text-xs text-slate-400 block">Confidence</span>
                      <span className="font-semibold">
                        {((prediction.confidence ?? 0) * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div className="p-3 rounded-lg bg-slate-950 border border-slate-800">
                      <span className="text-xs text-slate-400 block">Entropy</span>
                      <span className="font-semibold">{prediction.uncertainty_entropy}</span>
                    </div>
                    <div className="p-3 rounded-lg bg-slate-950 border border-slate-800">
                      <span className="text-xs text-slate-400 block">OOD Energy</span>
                      <span className="font-semibold">{prediction.ood_score ?? '—'}</span>
                    </div>
                  </div>
                  <div className="flex items-center justify-between p-3 rounded-lg bg-slate-950 border border-slate-800">
                    <span className="text-slate-400">Reliability Status</span>
                    <span
                      className={`text-xs font-medium px-2 py-0.5 rounded-full ${
                        prediction.abstained
                          ? 'bg-amber-500/20 text-amber-300'
                          : 'bg-emerald-500/20 text-emerald-300'
                      }`}
                    >
                      {prediction.abstained ? `Abstained (${prediction.abstention_reason})` : 'Accepted (Above Threshold)'}
                    </span>
                  </div>
                  {prediction.class_probabilities && (
                    <div className="p-3 rounded-lg bg-slate-950 border border-slate-800 space-y-2">
                      <span className="text-xs text-slate-400 block">Top Differential Candidates</span>
                      {Object.entries(prediction.class_probabilities)
                        .sort(([, a], [, b]) => b - a)
                        .slice(0, 5)
                        .map(([cls, prob]) => (
                          <div key={cls} className="space-y-1">
                            <div className="flex justify-between text-xs">
                              <span className="font-mono text-slate-300">{cls}</span>
                              <span className="text-cyan-300">{(prob * 100).toFixed(1)}%</span>
                            </div>
                            <div className="h-1.5 rounded-full bg-slate-800 overflow-hidden">
                              <div
                                className="h-full bg-cyan-400 rounded-full"
                                style={{ width: `${Math.min(100, prob * 100)}%` }}
                              />
                            </div>
                          </div>
                        ))}
                    </div>
                  )}
                  {prediction.abstained && (
                    <div className="p-3 rounded-lg bg-amber-950/60 border border-amber-700/60 text-xs text-amber-200">
                      <p className="font-semibold">
                        Unknown / outside training scope — please consult a dermatologist.
                      </p>
                      <p className="text-amber-300/80 mt-0.5">{prediction.abstention_reason}</p>
                    </div>
                  )}

                  {prediction.visual_triage && (
                    <div className="p-3 rounded-lg bg-slate-950 border border-slate-800 space-y-1.5">
                      <div className="flex items-center justify-between">
                        <span className="text-xs text-slate-400">Visual Severity Triage</span>
                        <span
                          className={`text-xs font-semibold px-2 py-0.5 rounded-full ${
                            prediction.visual_triage.band.startsWith('Severe')
                              ? 'bg-rose-500/20 text-rose-300'
                              : prediction.visual_triage.band === 'Moderate'
                                ? 'bg-amber-500/20 text-amber-300'
                                : 'bg-emerald-500/20 text-emerald-300'
                          }`}
                        >
                          {prediction.visual_triage.band}
                        </span>
                      </div>
                      {prediction.visual_triage.red_flags.length > 0 && (
                        <p className="text-xs text-amber-300">
                          Flags: {prediction.visual_triage.red_flags.join(' · ')}
                        </p>
                      )}
                      <p className="text-[11px] text-slate-400">{prediction.visual_triage.disclaimer}</p>
                    </div>
                  )}

                  {prediction.medical_info && (
                    <div className="p-3 rounded-lg bg-slate-950 border border-slate-800 space-y-1.5 text-xs">
                      <div className="flex items-center justify-between">
                        <span className="font-semibold text-cyan-300">
                          Medical Reference: {prediction.medical_info.disease}
                        </span>
                        <a
                          href={prediction.medical_info.source_url}
                          target="_blank"
                          rel="noreferrer"
                          className="text-cyan-400 hover:underline"
                        >
                          {prediction.medical_info.source} ↗
                        </a>
                      </div>
                      <p className="text-slate-300">{prediction.medical_info.summary}</p>
                      <p className="text-slate-400">{prediction.medical_info.when_to_see_doctor}</p>
                    </div>
                  )}

                  {prediction.review_queue && (
                    <p className="text-xs text-emerald-300">
                      Queued for anonymized research review (UUID: {prediction.review_queue.uuid}, EXIF stripped).
                    </p>
                  )}

                  <div className="flex items-center gap-2 text-xs">
                    <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                    <span>
                      Quality: {prediction.quality?.width}x{prediction.quality?.height} | Blur:{' '}
                      {prediction.quality?.blur_score} | Brightness: {prediction.quality?.brightness}
                    </span>
                  </div>
                  {prediction.gradcam_base64 ? (
                    <div>
                      <p className="text-xs text-slate-400 mb-1">
                        Grad-CAM Attribution (Research Aid Only)
                      </p>
                      <img
                        src={`data:image/png;base64,${prediction.gradcam_base64}`}
                        alt="Grad-CAM heatmap overlay"
                        className="w-48 h-48 rounded-lg border border-slate-700"
                      />
                    </div>
                  ) : (
                    <p className="text-xs text-slate-500">
                      Grad-CAM heatmap disabled on 512 MB low-memory cloud tier.
                    </p>
                  )}
                </div>
              )}
            </div>
          </section>
        )}

        {tab === 'datasets' && (
          <section className="p-5 rounded-xl bg-slate-900 border border-slate-800 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <h2 className="text-base font-semibold">
                Registered Datasets &amp; Provenance ({filteredDatasets.length})
              </h2>
              <div className="relative w-full sm:w-64">
                <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
                <input
                  type="search"
                  value={datasetQuery}
                  onChange={(e) => setDatasetQuery(e.target.value)}
                  placeholder="Filter by name, modality, license..."
                  aria-label="Filter datasets"
                  className="w-full pl-9 pr-3 py-1.5 rounded-lg bg-slate-950 border border-slate-700 text-xs text-slate-200 placeholder:text-slate-500 focus:outline-none focus:border-cyan-500"
                />
              </div>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-sm text-left">
                <thead className="text-xs text-slate-400 border-b border-slate-800">
                  <tr>
                    <th className="py-2 pr-4">Dataset</th>
                    <th className="py-2 pr-4">Modality</th>
                    <th className="py-2 pr-4">Images</th>
                    <th className="py-2 pr-4">Skin Tone</th>
                    <th className="py-2 pr-4">License</th>
                    <th className="py-2 pr-4">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800">
                  {filteredDatasets.map((d) => (
                    <tr key={d.dataset_id} className="hover:bg-slate-950/60 transition">
                      <td className="py-2.5 pr-4 font-medium text-cyan-300">{d.name}</td>
                      <td className="py-2.5 pr-4">{d.modality}</td>
                      <td className="py-2.5 pr-4">{d.approx_images}</td>
                      <td className="py-2.5 pr-4">{d.skin_tone_annotations}</td>
                      <td className="py-2.5 pr-4 text-xs">{d.license}</td>
                      <td className="py-2.5 pr-4 font-mono text-[11px]">
                        <span className="px-2 py-0.5 rounded bg-slate-950 border border-slate-800 text-slate-300">
                          {d.download_status}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        )}

        {tab === 'master' && (
          <section className="p-5 rounded-xl bg-slate-900 border border-slate-800 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-base font-semibold flex items-center gap-2">
                <ShieldCheck className="w-4 h-4 text-cyan-400" />
                Master Model Card &amp; Verification Metrics
              </h2>
              {masterModel?.sha256 && (
                <button
                  type="button"
                  onClick={() => {
                    navigator.clipboard?.writeText(masterModel.sha256 ?? '')
                    setCopiedSha(true)
                    setTimeout(() => setCopiedSha(false), 1800)
                  }}
                  className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-slate-950 border border-slate-800 hover:border-cyan-500/40 text-xs font-mono text-slate-300"
                >
                  {copiedSha ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5 text-slate-400" />}
                  {copiedSha ? 'SHA-256 Copied' : `SHA-256: ${masterModel.sha256.slice(0, 12)}...`}
                </button>
              )}
            </div>
            {!masterModel ? (
              <p className="text-sm text-slate-400">Master model metadata not loaded.</p>
            ) : (
              <div className="grid md:grid-cols-2 gap-4 text-sm">
                <div className="p-4 rounded-lg bg-slate-950 border border-slate-800 space-y-2">
                  <p><span className="text-slate-400">Model Name:</span> <span className="font-mono text-cyan-300">{masterModel.master_model_name}</span></p>
                  <p><span className="text-slate-400">Architecture:</span> {masterModel.selected_architecture} ({masterModel.is_ensemble ? 'Ensemble' : 'Single Backbone'})</p>
                  <p><span className="text-slate-400">Dataset:</span> {masterModel.dataset} (Synthetic: {String(Boolean(masterModel.is_synthetic))})</p>
                  <p><span className="text-slate-400">Classes:</span> {masterModel.num_classes ?? '—'}</p>
                  <p><span className="text-slate-400">Input Resolution:</span> {masterModel.img_size ?? 224}×{masterModel.img_size ?? 224}</p>
                  <p><span className="text-slate-400">Checkpoint Size:</span> {masterModel.model_size_mb} MB</p>
                </div>
                <div className="p-4 rounded-lg bg-slate-950 border border-slate-800 space-y-2">
                  <p><span className="text-slate-400">Held-Out Test Samples:</span> {masterModel.test_samples ?? '—'}</p>
                  <p><span className="text-slate-400">Top-1 Accuracy:</span> {(masterModel.test_accuracy * 100).toFixed(2)}%</p>
                  <p><span className="text-slate-400">Top-5 Accuracy:</span> {masterModel.test_top5_accuracy != null ? `${(masterModel.test_top5_accuracy * 100).toFixed(2)}%` : '—'}</p>
                  <p><span className="text-slate-400">Balanced Accuracy:</span> {masterModel.test_balanced_accuracy != null ? `${(masterModel.test_balanced_accuracy * 100).toFixed(2)}%` : '—'}</p>
                  <p><span className="text-slate-400">Macro F1:</span> {(masterModel.test_macro_f1 * 100).toFixed(2)}%</p>
                  <p><span className="text-slate-400">ECE (Calibration):</span> {masterModel.test_ece ?? '—'}</p>
                  <p><span className="text-slate-400">OOD Energy Threshold (p95):</span> {masterModel.ood_energy_threshold_p95 ?? '—'}</p>
                </div>
              </div>
            )}
          </section>
        )}
      </main>
    </div>
  )
}
