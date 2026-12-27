import React, { useCallback, useEffect, useMemo, useState } from 'react'
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  Brain,
  Check,
  CheckCircle2,
  Clock,
  Copy,
  Cpu,
  Database,
  Download,
  ExternalLink,
  Eye,
  FileImage,
  Layers,
  Loader2,
  RefreshCw,
  Search,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Upload,
  X,
} from 'lucide-react'
import type {
  DatasetRow,
  HistoryItem,
  MasterModelInfo,
  ModelSummary,
  PredictionResult,
  Tab,
} from './types'

const DISCLAIMER =
  'DermaFair AI is an academic research and educational platform. Its predictions are experimental, may be inaccurate, and are not intended for diagnosis, treatment, or medical decision-making. Consult a qualified healthcare professional for medical concerns.'

const MAX_BYTES = 10 * 1024 * 1024
const ALLOWED_MIME = new Set(['image/jpeg', 'image/png', 'image/webp'])
const ALLOWED_EXT = /\.(jpe?g|png|webp)$/i

function MetricBar({
  label,
  valuePct,
  displayValue,
  accent = 'from-cyan-400 to-sky-500',
  hint,
}: {
  label: string
  valuePct: number
  displayValue: string
  accent?: string
  hint?: string
}) {
  return (
    <div className="p-4 rounded-xl bg-slate-900/75 border border-slate-800/90 hover:border-slate-700/90 transition">
      <div className="flex items-center justify-between gap-2">
        <span className="text-[11px] font-medium uppercase tracking-wider text-slate-400">{label}</span>
        <span className="text-lg font-bold font-mono text-slate-100">{displayValue}</span>
      </div>
      <div className="mt-2.5 h-1.5 w-full rounded-full bg-slate-800 overflow-hidden">
        <div
          className={`h-full rounded-full bg-gradient-to-r ${accent} transition-all duration-500`}
          style={{ width: `${Math.max(2, Math.min(100, valuePct))}%` }}
        />
      </div>
      {hint && <p className="mt-2 text-[11px] text-slate-500">{hint}</p>}
    </div>
  )
}

export default function App() {
  const [tab, setTab] = useState<Tab>('overview')
  const [models, setModels] = useState<ModelSummary[]>([])
  const [masterModel, setMasterModel] = useState<MasterModelInfo | null>(null)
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
  const [history, setHistory] = useState<HistoryItem[]>([])

  const loadDashboard = useCallback(async () => {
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
      const [ov, mm, ds] = await Promise.all([ovRes.json(), mmRes.json(), dsRes.json()])
      setModels(ov.models ?? [])
      setMasterModel(mm.master_model ?? null)
      setDatasets(ds.datasets ?? [])
    } catch {
      setApiError(
        'Unable to reach the DermaFair AI backend API. If hosted on Render free tier, wait ~30s for cold start and click Retry.',
      )
    } finally {
      setApiLoading(false)
    }
  }, [])

  useEffect(() => {
    loadDashboard()
  }, [loadDashboard])

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl)
    }
  }, [previewUrl])

  const selectFile = useCallback((f: File | null) => {
    setPrediction(null)
    setPredictError(null)
    if (!f) {
      setFile(null)
      setPreviewUrl(null)
      return
    }
    if (!ALLOWED_MIME.has(f.type) && !ALLOWED_EXT.test(f.name)) {
      setFile(null)
      setPreviewUrl(null)
      setPredictError('Unsupported format. Please upload a JPG, JPEG, PNG, or WebP image.')
      return
    }
    if (f.size > MAX_BYTES) {
      setFile(null)
      setPreviewUrl(null)
      setPredictError('File exceeds the 10 MB limit. Please choose a smaller image.')
      return
    }
    setFile(f)
    setPreviewUrl(URL.createObjectURL(f))
  }, [])

  useEffect(() => {
    if (tab !== 'analyze') return
    const onPaste = (e: ClipboardEvent) => {
      const items = e.clipboardData?.items
      if (!items) return
      for (const item of items) {
        if (item.type.startsWith('image/')) {
          const pasted = item.getAsFile()
          if (pasted) {
            selectFile(pasted)
            break
          }
        }
      }
    }
    window.addEventListener('paste', onPaste)
    return () => window.removeEventListener('paste', onPaste)
  }, [tab, selectFile])

  const activeDatasetKey = useMemo(
    () => (masterModel?.dataset ?? 'scin').split(/[ (\s]/)[0].toLowerCase(),
    [masterModel?.dataset],
  )

  const modelDatasets = useMemo(
    () =>
      datasets.filter(
        (d) =>
          d.dataset_id.toLowerCase().includes(activeDatasetKey) ||
          d.name.toLowerCase().includes(activeDatasetKey),
      ),
    [datasets, activeDatasetKey],
  )

  const filteredDatasets = useMemo(() => {
    const q = datasetQuery.trim().toLowerCase()
    if (!q) return modelDatasets
    return modelDatasets.filter(
      (d) =>
        d.name.toLowerCase().includes(q) ||
        d.modality.toLowerCase().includes(q) ||
        d.license.toLowerCase().includes(q) ||
        d.download_status.toLowerCase().includes(q),
    )
  }, [modelDatasets, datasetQuery])

  const handlePredict = async () => {
    if (!file) return
    setPredictLoading(true)
    setPredictError(null)
    try {
      const form = new FormData()
      form.append('file', file)
      form.append('model_name', masterModel?.master_model_name ?? 'dermafair_master_114_v1')
      form.append('consent_research_review', String(consentResearchReview))
      const res = await fetch('/api/v1/predict', { method: 'POST', body: form })
      const data: PredictionResult = await res.json()
      if (!res.ok) {
        setPredictError((data as { detail?: string }).detail || 'Prediction request failed.')
      } else {
        setPrediction(data)
        if (data.model_available) {
          setHistory((prev) => [
            {
              id: `${Date.now()}`,
              filename: file.name,
              timestamp: new Date().toLocaleTimeString(),
              result: data,
            },
            ...prev.slice(0, 4),
          ])
        }
      }
    } catch {
      setPredictError(
        'Backend request failed or timed out. If the server is waking from cold start, please retry in 30 seconds.',
      )
    } finally {
      setPredictLoading(false)
    }
  }

  const exportPredictionJson = () => {
    if (!prediction) return
    const blob = new Blob([JSON.stringify(prediction, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `dermafair-prediction-${Date.now()}.json`
    a.click()
    URL.revokeObjectURL(url)
  }

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col relative">
      <div className="pointer-events-none fixed inset-0 bg-grid-slate opacity-35" />
      <div className="pointer-events-none fixed inset-x-0 top-0 h-80 bg-[radial-gradient(ellipse_75%_60%_at_50%_0%,rgba(6,182,212,0.14),transparent)]" />

      {/* Medical Disclaimer Banner */}
      <div className="relative z-30 bg-amber-950/80 border-b border-amber-700/40 px-4 py-2 text-[11px] text-amber-200 flex items-center gap-2 justify-center text-center backdrop-blur-sm">
        <AlertTriangle className="w-3.5 h-3.5 shrink-0 text-amber-400" />
        <span>{DISCLAIMER}</span>
      </div>

      {/* Sticky Glass Header */}
      <header className="sticky top-0 z-20 border-b border-slate-800/80 bg-slate-950/80 backdrop-blur-xl">
        <div className="max-w-6xl mx-auto px-4 py-3.5 flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="relative p-2.5 rounded-xl bg-gradient-to-br from-cyan-500/20 to-indigo-500/20 border border-cyan-500/30 shadow-lg shadow-cyan-950/40">
              <Brain className="w-6 h-6 text-cyan-300" />
            </div>
            <div>
              <div className="flex items-center gap-2.5 flex-wrap">
                <h1 className="text-lg font-bold tracking-tight bg-gradient-to-r from-white to-slate-300 bg-clip-text text-transparent">
                  DermaFair AI
                </h1>
                <span
                  className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[11px] font-medium border ${
                    apiError
                      ? 'bg-rose-500/10 border-rose-500/30 text-rose-300'
                      : apiLoading
                        ? 'bg-slate-800/90 border-slate-700 text-slate-300'
                        : 'bg-emerald-500/10 border-emerald-500/30 text-emerald-300'
                  }`}
                >
                  <span
                    className={`w-1.5 h-1.5 rounded-full ${
                      apiError ? 'bg-rose-400' : apiLoading ? 'bg-slate-400 animate-pulse' : 'bg-emerald-400 shadow-[0_0_8px_rgba(52,211,153,0.8)]'
                    }`}
                  />
                  {apiError
                    ? 'Offline'
                    : apiLoading
                      ? 'Connecting'
                      : `Live · ${masterModel?.num_classes ?? 117} classes`}
                </span>
              </div>
              <p className="text-xs text-slate-400">
                Clinical Skin-Lesion Research Console &amp; Open-Set Abstention
              </p>
            </div>
          </div>

          <nav
            className="flex flex-wrap gap-1 p-1 rounded-xl bg-slate-900/90 border border-slate-800"
            aria-label="Primary"
          >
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
                className={`px-3.5 py-1.5 rounded-lg text-xs sm:text-sm font-medium flex items-center gap-1.5 transition ${
                  tab === id
                    ? 'bg-gradient-to-r from-cyan-500/20 to-sky-500/15 text-cyan-200 border border-cyan-500/40 shadow-sm'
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

      <main className="relative z-10 max-w-6xl w-full mx-auto px-4 py-7 space-y-6 flex-1">
        {apiError && (
          <div className="p-4 rounded-xl bg-rose-950/60 border border-rose-700/50 text-sm text-rose-200 flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2.5">
              <AlertTriangle className="w-4 h-4 shrink-0 text-rose-400" />
              <span>{apiError}</span>
            </div>
            <button
              type="button"
              onClick={loadDashboard}
              className="px-3 py-1.5 rounded-lg bg-rose-900/70 hover:bg-rose-800 text-xs font-medium inline-flex items-center gap-1.5"
            >
              <RefreshCw className="w-3.5 h-3.5" />
              Retry
            </button>
          </div>
        )}

        {tab === 'overview' && (
          <section className="space-y-6 animate-fade-in">
            {/* Hero Console */}
            <div className="p-6 rounded-2xl bg-gradient-to-br from-slate-900/95 via-slate-900/90 to-cyan-950/40 border border-slate-800 shadow-2xl shadow-slate-950/60 grid lg:grid-cols-12 gap-6 items-center">
              <div className="lg:col-span-7 space-y-3">
                <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-cyan-500/10 border border-cyan-500/25 text-[11px] font-medium text-cyan-300">
                  <Sparkles className="w-3.5 h-3.5" />
                  Open-Set Dermatology Research Platform
                </span>
                <h2 className="text-2xl sm:text-3xl font-bold tracking-tight text-white">
                  {masterModel?.master_model_name ?? 'dermafair_master_114_v1'}
                </h2>
                <p className="text-sm text-slate-300 leading-relaxed max-w-2xl">
                  Built on Google SCIN ({masterModel?.num_classes ?? 117} skin conditions) with energy-based out-of-distribution abstention, visual severity triage, and cached NIH MedlinePlus educational guidance.
                </p>
                <div className="flex flex-wrap gap-3 pt-1">
                  <button
                    onClick={() => setTab('analyze')}
                    className="px-4 py-2.5 rounded-xl bg-gradient-to-r from-cyan-600 to-sky-600 hover:from-cyan-500 hover:to-sky-500 text-sm font-semibold text-white inline-flex items-center gap-2 transition shadow-lg shadow-cyan-950/60"
                  >
                    Launch Image Analysis
                    <ArrowRight className="w-4 h-4" />
                  </button>
                  <button
                    onClick={() => setTab('master')}
                    className="px-4 py-2.5 rounded-xl bg-slate-950/80 hover:bg-slate-800 border border-slate-700 text-sm font-medium text-slate-200 inline-flex items-center gap-2 transition"
                  >
                    <ShieldCheck className="w-4 h-4 text-cyan-400" />
                    Inspect Model Card
                  </button>
                </div>
              </div>

              {/* Pipeline Architecture Strip */}
              <div className="lg:col-span-5 p-4 rounded-xl bg-slate-950/80 border border-slate-800/90 space-y-2.5">
                <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
                  <Layers className="w-3.5 h-3.5 text-cyan-400" />
                  Live Inference Pipeline
                </p>
                {[
                  ['01', 'Upload & Quality Check', 'EXIF strip, blur & brightness'],
                  ['02', `${masterModel?.selected_architecture ?? 'DenseNet121'} Backbone`, `${masterModel?.img_size ?? 224}×${masterModel?.img_size ?? 224} · ${masterModel?.num_classes ?? 117} classes`],
                  ['03', 'OOD & Uncertainty Gate', 'Abstains on low-energy / OOD inputs'],
                  ['04', 'Triage & NIH Reference', 'Visual band + MedlinePlus cache'],
                ].map(([num, title, desc]) => (
                  <div key={num} className="flex items-center gap-3 p-2 rounded-lg bg-slate-900/70 border border-slate-800/70">
                    <span className="text-[11px] font-mono font-bold text-cyan-400 bg-cyan-950/60 border border-cyan-500/25 px-2 py-0.5 rounded">
                      {num}
                    </span>
                    <div className="min-w-0">
                      <p className="text-xs font-semibold text-slate-200">{title}</p>
                      <p className="text-[11px] text-slate-400 truncate">{desc}</p>
                    </div>
                  </div>
                ))}
              </div>
            </div>

            {/* KPI Metric Gauges */}
            {apiLoading ? (
              <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-4" aria-busy="true">
                {[0, 1, 2, 3].map((i) => (
                  <div key={i} className="p-4 rounded-xl bg-slate-900/80 border border-slate-800 space-y-3 animate-pulse">
                    <div className="h-3 w-24 bg-slate-800 rounded" />
                    <div className="h-2 w-full bg-slate-800 rounded" />
                  </div>
                ))}
              </div>
            ) : (
              <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-4">
                <MetricBar
                  label="Top-1 Accuracy"
                  valuePct={(masterModel?.test_accuracy ?? 0) * 100}
                  displayValue={masterModel ? `${(masterModel.test_accuracy * 100).toFixed(2)}%` : '—'}
                  hint={`Held-out n=${masterModel?.test_samples ?? '—'}`}
                />
                <MetricBar
                  label="Top-5 Accuracy"
                  valuePct={(masterModel?.test_top5_accuracy ?? 0) * 100}
                  displayValue={
                    masterModel?.test_top5_accuracy != null
                      ? `${(masterModel.test_top5_accuracy * 100).toFixed(2)}%`
                      : '—'
                  }
                  accent="from-emerald-400 to-teal-500"
                  hint="Top-5 differential recall"
                />
                <MetricBar
                  label="Macro F1"
                  valuePct={(masterModel?.test_macro_f1 ?? 0) * 100}
                  displayValue={masterModel ? `${(masterModel.test_macro_f1 * 100).toFixed(2)}%` : '—'}
                  accent="from-violet-400 to-indigo-500"
                  hint={`Across ${masterModel?.num_classes ?? 117} classes`}
                />
                <MetricBar
                  label="Calibration (ECE)"
                  valuePct={Math.max(5, 100 - (masterModel?.test_ece ?? 0) * 500)}
                  displayValue={masterModel?.test_ece != null ? String(masterModel.test_ece) : '—'}
                  accent="from-amber-400 to-orange-500"
                  hint="Lower ECE = better calibrated"
                />
              </div>
            )}

            {/* Evaluated Model Table */}
            <div className="p-5 rounded-2xl bg-slate-900/80 border border-slate-800 backdrop-blur-sm">
              <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                <h3 className="text-sm font-semibold text-slate-200">Evaluated Platform Model</h3>
                <span className="text-xs text-slate-400 font-mono">
                  Active Dataset: {modelDatasets[0]?.name ?? 'SCIN — Google Research'}
                </span>
              </div>
              {apiLoading ? (
                <div className="h-16 bg-slate-950/60 rounded-lg animate-pulse" />
              ) : models.length === 0 ? (
                <p className="text-sm text-slate-400">No evaluation summary found.</p>
              ) : (
                <div className="overflow-x-auto">
                  <table className="w-full text-sm text-left">
                    <thead className="text-xs text-slate-400 border-b border-slate-800">
                      <tr>
                        <th className="py-2.5 pr-4">Model</th>
                        <th className="py-2.5 pr-4">Dataset</th>
                        <th className="py-2.5 pr-4">Top-1 Acc</th>
                        <th className="py-2.5 pr-4">Top-5 Acc</th>
                        <th className="py-2.5 pr-4">Balanced Acc</th>
                        <th className="py-2.5 pr-4">Macro F1</th>
                        <th className="py-2.5 pr-4">ECE</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/80">
                      {models.map((m) => (
                        <tr key={m.architecture} className="hover:bg-slate-950/50 transition">
                          <td className="py-3 pr-4 font-mono text-cyan-300 font-medium">{m.architecture}</td>
                          <td className="py-3 pr-4 text-slate-300">{m.dataset}</td>
                          <td className="py-3 pr-4 font-mono">{(m.accuracy * 100).toFixed(1)}%</td>
                          <td className="py-3 pr-4 font-mono text-emerald-300">
                            {m.top5_accuracy != null ? `${(m.top5_accuracy * 100).toFixed(1)}%` : '—'}
                          </td>
                          <td className="py-3 pr-4 font-mono">{(m.balanced_accuracy * 100).toFixed(1)}%</td>
                          <td className="py-3 pr-4 font-mono">{(m.macro_f1 * 100).toFixed(1)}%</td>
                          <td className="py-3 pr-4 font-mono">{m.ece.toFixed(4)}</td>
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
          <section className="space-y-6 animate-fade-in">
            <div className="grid lg:grid-cols-12 gap-6">
              {/* Left Input Panel */}
              <div className="lg:col-span-5 p-5 rounded-2xl bg-slate-900/85 border border-slate-800 space-y-4">
                <div className="flex items-center justify-between gap-2">
                  <h2 className="text-base font-semibold flex items-center gap-2">
                    <FileImage className="w-4 h-4 text-cyan-400" />
                    Skin Image Analysis
                  </h2>
                  <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-slate-950 border border-slate-800 text-cyan-300">
                    {masterModel?.num_classes ?? 117} classes
                  </span>
                </div>

                <div className="p-3 rounded-xl bg-slate-950/90 border border-slate-800 text-xs text-slate-300 flex flex-wrap items-center justify-between gap-2">
                  <span>
                    Active Model:{' '}
                    <span className="font-mono text-cyan-300">
                      {masterModel?.master_model_name ?? 'dermafair_master_114_v1'}
                    </span>
                  </span>
                  <span className="text-slate-400">{masterModel?.selected_architecture ?? 'densenet121'}</span>
                </div>

                <div>
                  <span className="block text-xs text-slate-400 mb-1.5">
                    Upload or paste (<kbd className="px-1.5 py-0.5 rounded bg-slate-800 text-[10px] border border-slate-700">Ctrl+V</kbd>) lesion image
                  </span>
                  <label
                    htmlFor="lesion-upload"
                    tabIndex={0}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' || e.key === ' ') {
                        e.preventDefault()
                        document.getElementById('lesion-upload')?.click()
                      }
                    }}
                    onDragOver={(e) => {
                      e.preventDefault()
                      setDragActive(true)
                    }}
                    onDragLeave={() => setDragActive(false)}
                    onDrop={(e) => {
                      e.preventDefault()
                      setDragActive(false)
                      selectFile(e.dataTransfer.files?.[0] ?? null)
                    }}
                    className={`flex flex-col items-center justify-center p-7 rounded-xl border-2 border-dashed cursor-pointer transition text-center focus:outline-none focus:border-cyan-400 ${
                      dragActive
                        ? 'border-cyan-400 bg-cyan-950/30 scale-[1.01]'
                        : 'border-slate-700/80 bg-slate-950/60 hover:border-cyan-500/60 hover:bg-slate-950'
                    }`}
                  >
                    <div className="p-3 rounded-full bg-cyan-500/10 border border-cyan-500/20 mb-2.5">
                      <Upload className="w-5 h-5 text-cyan-400" />
                    </div>
                    <span className="text-sm font-medium text-slate-200">
                      Click to choose or drag &amp; drop
                    </span>
                    <span className="text-xs text-slate-400 mt-1">
                      JPG, JPEG, PNG, or WebP · Max 10 MB
                    </span>
                    <input
                      id="lesion-upload"
                      name="file"
                      type="file"
                      accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp"
                      onChange={(e) => selectFile(e.target.files?.[0] ?? null)}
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
                      <p className="text-[11px] text-emerald-400 mt-0.5">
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

                <label htmlFor="consent-research-review" className="flex items-start gap-2.5 text-xs text-slate-300 cursor-pointer p-2.5 rounded-lg bg-slate-950/60 border border-slate-800/70">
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
                  className="w-full justify-center px-4 py-2.5 rounded-xl bg-gradient-to-r from-cyan-600 to-sky-600 hover:from-cyan-500 hover:to-sky-500 disabled:opacity-45 text-sm font-semibold text-white inline-flex items-center gap-2 transition shadow-lg shadow-cyan-950/50"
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

              {/* Right Results Panel */}
              <div className="lg:col-span-7 p-5 rounded-2xl bg-slate-900/85 border border-slate-800 space-y-4">
                <div className="flex items-center justify-between gap-2">
                  <h2 className="text-base font-semibold flex items-center gap-2">
                    <Eye className="w-4 h-4 text-cyan-400" />
                    Prediction &amp; Reliability Output
                  </h2>
                  {prediction?.model_available && (
                    <button
                      type="button"
                      onClick={exportPredictionJson}
                      className="px-2.5 py-1 rounded-lg bg-slate-950 border border-slate-800 hover:border-cyan-500/40 text-xs text-slate-300 inline-flex items-center gap-1.5 transition"
                    >
                      <Download className="w-3.5 h-3.5 text-cyan-400" />
                      Export JSON
                    </button>
                  )}
                </div>

                {!prediction ? (
                  <div className="p-6 rounded-xl bg-slate-950/70 border border-slate-800/80 space-y-4 text-xs text-slate-400">
                    <p className="text-sm font-medium text-slate-200">Ready for Experimental Inference</p>
                    <div className="grid sm:grid-cols-2 gap-3">
                      {[
                        ['Quality & EXIF Check', 'Validates resolution, blur, brightness, and strips GPS metadata.'],
                        ['OOD Abstention Gate', 'Flags unknown or non-skin inputs via energy & entropy thresholds.'],
                        ['Top-5 Differential', 'Ranked class probabilities across all 117 SCIN conditions.'],
                        ['Triage & NIH Reference', 'Visual severity indicators plus cached MedlinePlus summary.'],
                      ].map(([t, d]) => (
                        <div key={t} className="p-3 rounded-lg bg-slate-900/70 border border-slate-800/80">
                          <p className="font-semibold text-slate-200">{t}</p>
                          <p className="mt-1 text-slate-400 leading-relaxed">{d}</p>
                        </div>
                      ))}
                    </div>
                  </div>
                ) : !prediction.model_available ? (
                  <p className="text-sm text-amber-300">{prediction.message}</p>
                ) : (
                  <div className="space-y-3.5 text-sm">
                    {/* Hero Prediction Banner */}
                    <div
                      className={`p-4 rounded-xl border flex flex-wrap items-center justify-between gap-3 ${
                        prediction.abstained
                          ? 'bg-amber-950/35 border-amber-700/50'
                          : 'bg-cyan-950/30 border-cyan-500/40'
                      }`}
                    >
                      <div>
                        <p className="text-[11px] uppercase tracking-wider text-slate-400">
                          {prediction.abstained ? 'Abstention Result' : 'Top Predicted Condition'}
                        </p>
                        <p className={`text-lg font-bold font-mono mt-0.5 ${prediction.is_unknown ? 'text-amber-300' : 'text-cyan-300'}`}>
                          {prediction.predicted_class}
                        </p>
                      </div>
                      <span
                        className={`inline-flex items-center gap-1.5 text-xs font-semibold px-3 py-1 rounded-full ${
                          prediction.abstained
                            ? 'bg-amber-500/20 text-amber-300 border border-amber-500/30'
                            : 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/30'
                        }`}
                      >
                        {prediction.abstained ? <ShieldAlert className="w-3.5 h-3.5" /> : <ShieldCheck className="w-3.5 h-3.5" />}
                        {prediction.abstained ? `Abstained (${prediction.abstention_reason})` : 'Accepted'}
                      </span>
                    </div>

                    {prediction.is_unknown && prediction.top_candidate && (
                      <div className="flex items-center justify-between p-3 rounded-lg bg-amber-950/40 border border-amber-700/40 text-xs text-amber-200">
                        <span>Closest Known Candidate ({prediction.known_classes_count} classes)</span>
                        <span className="font-mono font-semibold">{prediction.top_candidate}</span>
                      </div>
                    )}

                    <div className="grid grid-cols-3 gap-3">
                      <div className="p-3 rounded-xl bg-slate-950 border border-slate-800">
                        <span className="text-[11px] text-slate-400 block">Confidence</span>
                        <span className="text-base font-bold font-mono text-slate-100">
                          {((prediction.confidence ?? 0) * 100).toFixed(1)}%
                        </span>
                      </div>
                      <div className="p-3 rounded-xl bg-slate-950 border border-slate-800">
                        <span className="text-[11px] text-slate-400 block">Entropy</span>
                        <span className="text-base font-bold font-mono text-slate-100">
                          {prediction.uncertainty_entropy}
                        </span>
                      </div>
                      <div className="p-3 rounded-xl bg-slate-950 border border-slate-800">
                        <span className="text-[11px] text-slate-400 block">OOD Energy</span>
                        <span className="text-base font-bold font-mono text-slate-100">
                          {prediction.ood_score ?? '—'}
                        </span>
                      </div>
                    </div>

                    {prediction.class_probabilities && (
                      <div className="p-3.5 rounded-xl bg-slate-950 border border-slate-800 space-y-2.5">
                        <span className="text-xs font-medium text-slate-400 block">Top Differential Candidates</span>
                        {Object.entries(prediction.class_probabilities)
                          .sort(([, a], [, b]) => b - a)
                          .slice(0, 5)
                          .map(([cls, prob], idx) => (
                            <div key={cls} className="space-y-1">
                              <div className="flex justify-between text-xs">
                                <span className="font-mono text-slate-200">
                                  <span className="text-slate-500 mr-1.5">#{idx + 1}</span>
                                  {cls}
                                </span>
                                <span className="text-cyan-300 font-mono">{(prob * 100).toFixed(1)}%</span>
                              </div>
                              <div className="h-1.5 rounded-full bg-slate-800 overflow-hidden">
                                <div
                                  className="h-full bg-gradient-to-r from-cyan-400 to-sky-500 rounded-full transition-all duration-300"
                                  style={{ width: `${Math.min(100, prob * 100)}%` }}
                                />
                              </div>
                            </div>
                          ))}
                      </div>
                    )}

                    {prediction.visual_triage && (
                      <div className="p-3.5 rounded-xl bg-slate-950 border border-slate-800 space-y-1.5">
                        <div className="flex items-center justify-between">
                          <span className="text-xs text-slate-400">Visual Severity Triage</span>
                          <span
                            className={`text-xs font-semibold px-2.5 py-0.5 rounded-full ${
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
                      <div className="p-3.5 rounded-xl bg-slate-950 border border-slate-800 space-y-1.5 text-xs">
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-semibold text-cyan-300">
                            Medical Reference: {prediction.medical_info.disease}
                          </span>
                          <a
                            href={prediction.medical_info.source_url}
                            target="_blank"
                            rel="noreferrer"
                            className="text-cyan-400 hover:underline inline-flex items-center gap-1 shrink-0"
                          >
                            {prediction.medical_info.source}
                            <ExternalLink className="w-3 h-3" />
                          </a>
                        </div>
                        <p className="text-slate-300 leading-relaxed">{prediction.medical_info.summary}</p>
                        <p className="text-slate-400">{prediction.medical_info.when_to_see_doctor}</p>
                      </div>
                    )}

                    {prediction.review_queue && (
                      <p className="text-xs text-emerald-300">
                        Queued for anonymized research review (UUID: {prediction.review_queue.uuid}, EXIF stripped).
                      </p>
                    )}

                    <div className="flex flex-wrap items-center justify-between gap-2 pt-1 text-xs text-slate-400">
                      <span className="inline-flex items-center gap-1.5 text-slate-300">
                        <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                        Quality: {prediction.quality?.width}×{prediction.quality?.height} · Blur:{' '}
                        {prediction.quality?.blur_score} · Brightness: {prediction.quality?.brightness}
                      </span>
                      {!prediction.gradcam_base64 && (
                        <span className="text-slate-500">Grad-CAM disabled on 512 MB tier</span>
                      )}
                    </div>
                    {prediction.gradcam_base64 && (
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
                    )}
                  </div>
                )}
              </div>
            </div>

            {history.length > 0 && (
              <div className="p-4 rounded-2xl bg-slate-900/85 border border-slate-800 space-y-2.5">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
                  <Clock className="w-3.5 h-3.5" />
                  Recent Session Analyses (In-Memory Only)
                </h3>
                <div className="flex flex-wrap gap-2">
                  {history.map((h) => (
                    <button
                      key={h.id}
                      type="button"
                      onClick={() => setPrediction(h.result)}
                      className="px-3 py-1.5 rounded-lg bg-slate-950 border border-slate-800 hover:border-cyan-500/40 text-xs text-left transition"
                    >
                      <span className="font-mono text-cyan-300">{h.result.predicted_class}</span>
                      <span className="text-slate-400">
                        {' '}· {((h.result.confidence ?? 0) * 100).toFixed(0)}% · {h.filename} ({h.timestamp})
                      </span>
                    </button>
                  ))}
                </div>
              </div>
            )}
          </section>
        )}

        {tab === 'datasets' && (
          <section className="p-5 rounded-2xl bg-slate-900/85 border border-slate-800 space-y-4 animate-fade-in">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-base font-semibold">
                  Active Model Dataset &amp; Provenance ({filteredDatasets.length})
                </h2>
                <p className="text-xs text-slate-400 mt-0.5">
                  Showing only the training &amp; evaluation dataset used by {masterModel?.master_model_name ?? 'dermafair_master_114_v1'}.
                </p>
              </div>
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
                    <th className="py-2.5 pr-4">Dataset</th>
                    <th className="py-2.5 pr-4">Modality</th>
                    <th className="py-2.5 pr-4">Images</th>
                    <th className="py-2.5 pr-4">Skin Tone</th>
                    <th className="py-2.5 pr-4">License</th>
                    <th className="py-2.5 pr-4">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/80">
                  {filteredDatasets.map((d) => (
                    <tr key={d.dataset_id} className="hover:bg-slate-950/60 transition">
                      <td className="py-3 pr-4 font-medium text-cyan-300">{d.name}</td>
                      <td className="py-3 pr-4">{d.modality}</td>
                      <td className="py-3 pr-4 font-mono">{d.approx_images}</td>
                      <td className="py-3 pr-4">{d.skin_tone_annotations}</td>
                      <td className="py-3 pr-4 text-xs">{d.license}</td>
                      <td className="py-3 pr-4 font-mono text-[11px]">
                        <span className="px-2.5 py-0.5 rounded-full bg-emerald-500/10 border border-emerald-500/30 text-emerald-300">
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
          <section className="p-5 rounded-2xl bg-slate-900/85 border border-slate-800 space-y-5 animate-fade-in">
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
                  className="inline-flex items-center gap-1.5 px-3 py-1 rounded-lg bg-slate-950 border border-slate-800 hover:border-cyan-500/40 text-xs font-mono text-slate-300 transition"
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
                <div className="p-4 rounded-xl bg-slate-950 border border-slate-800 space-y-2.5">
                  <p><span className="text-slate-400">Model Name:</span> <span className="font-mono text-cyan-300">{masterModel.master_model_name}</span></p>
                  <p><span className="text-slate-400">Architecture:</span> {masterModel.selected_architecture} ({masterModel.is_ensemble ? 'Ensemble' : 'Single Backbone'})</p>
                  <p><span className="text-slate-400">Dataset:</span> {masterModel.dataset} (Synthetic: {String(Boolean(masterModel.is_synthetic))})</p>
                  <p><span className="text-slate-400">Classes:</span> {masterModel.num_classes ?? '—'}</p>
                  <p><span className="text-slate-400">Input Resolution:</span> {masterModel.img_size ?? 224}×{masterModel.img_size ?? 224}</p>
                  <p><span className="text-slate-400">Checkpoint Size:</span> {masterModel.model_size_mb} MB</p>
                </div>
                <div className="p-4 rounded-xl bg-slate-950 border border-slate-800 space-y-2.5">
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

      <footer className="relative z-10 border-t border-slate-800/80 bg-slate-900/40 px-4 py-3 text-center text-[11px] text-slate-500">
        DermaFair AI · Academic Research Prototype (Not Clinically Validated) ·{' '}
        <a href="https://dermafair-ai-api.onrender.com/docs" target="_blank" rel="noreferrer" className="text-cyan-400 hover:underline">
          API Docs
        </a>{' '}
        ·{' '}
        <a href="https://github.com/dhinak0210-pixel/dermafair-ai" target="_blank" rel="noreferrer" className="text-cyan-400 hover:underline">
          GitHub
        </a>
      </footer>
    </div>
  )
}
