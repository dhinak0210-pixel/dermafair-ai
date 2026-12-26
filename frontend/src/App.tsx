import React, { useEffect, useState } from 'react'
import {
  Activity,
  AlertTriangle,
  BarChart3,
  Brain,
  CheckCircle2,
  Cpu,
  Database,
  Eye,
  Scale,
  Upload,
} from 'lucide-react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

type Tab = 'overview' | 'analyze' | 'fairness' | 'analytics' | 'datasets' | 'master'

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

interface FairnessModel {
  architecture: string
  dataset: string
  is_synthetic: boolean
  fairness: {
    max_min_recall_gap: number
    note?: string
    subgroups: Record<
      string,
      {
        sample_count: number
        accuracy: number
        accuracy_ci_95: [number, number]
        precision_macro: number
        recall_macro: number
        f1_macro: number
        ece: number
      }
    >
  }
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
  const [benchmarks, setBenchmarks] = useState<Array<{
    track: string
    backbone: string
    dataset?: string
    n_test?: number
    top1_accuracy?: number
    top2_accuracy?: number
    top3_accuracy?: number
    balanced_accuracy?: number
    macro_f1?: number
    ece?: number
    fairness?: { max_min_recall_gap?: number }
  }>>([])
  const [datasets, setDatasets] = useState<DatasetRow[]>([])
  const [fairnessModels, setFairnessModels] = useState<FairnessModel[]>([])
  const [selectedFairnessIdx, setSelectedFairnessIdx] = useState(0)
  const [analytics, setAnalytics] = useState<{
    comparison: Array<{ name: string; top1: number; balanced_acc: number; macro_f1: number; top2?: number | null; top3?: number | null; ece?: number | null }>
    calibration: Array<{ subgroup: string; ece: number; sample_count: number; low_power: boolean }>
    max_min_recall_gap?: number | null
  } | null>(null)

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
        const [ovRes, mmRes, dsRes, frRes, anRes] = await Promise.all([
          fetch('/api/v1/overview'),
          fetch('/api/v1/master-model'),
          fetch('/api/v1/datasets'),
          fetch('/api/v1/fairness'),
          fetch('/api/v1/analytics'),
        ])
        if (!ovRes.ok || !mmRes.ok || !dsRes.ok || !frRes.ok) {
          throw new Error('One or more backend API endpoints returned an error.')
        }
        const [ov, mm, ds, fr] = await Promise.all([
          ovRes.json(),
          mmRes.json(),
          dsRes.json(),
          frRes.json(),
        ])
        if (cancelled) return
        setModels(ov.models ?? [])
        setMasterModel(mm.master_model ?? null)
        setBenchmarks(mm.benchmarks ?? [])
        setDatasets(ds.datasets ?? [])
        const frList: FairnessModel[] = fr.models ?? []
        setFairnessModels(frList)
        // Prefer SCIN 3-FST model in fairness view if available
        const scinIdx = frList.findIndex(
          (m) => m.dataset.includes('scin') && Object.keys(m.fairness.subgroups).length >= 2,
        )
        if (scinIdx >= 0) setSelectedFairnessIdx(scinIdx)
        if (anRes.ok) {
          setAnalytics(await anRes.json())
        }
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

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0] ?? null
    setFile(f)
    setPrediction(null)
    setPredictError(null)
    if (f) setPreviewUrl(URL.createObjectURL(f))
  }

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

  const activeFairness = fairnessModels[selectedFairnessIdx] ?? fairnessModels[0]
  const fairnessChartData = activeFairness
    ? Object.entries(activeFairness.fairness.subgroups).map(([group, m]) => ({
        group: `${group} (n=${m.sample_count})`,
        accuracy: m.accuracy,
        recall: m.recall_macro,
        ece: m.ece,
      }))
    : []

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      {/* Medical Disclaimer Banner */}
      <div className="bg-amber-950/70 border-b border-amber-700/50 px-4 py-2.5 text-xs text-amber-200 flex items-center gap-2 justify-center">
        <AlertTriangle className="w-4 h-4 shrink-0 text-amber-400" />
        <span>{DISCLAIMER}</span>
      </div>

      {/* Header */}
      <header className="border-b border-slate-800 bg-slate-900/60 backdrop-blur">
        <div className="max-w-6xl mx-auto px-4 py-4 flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <Brain className="w-7 h-7 text-cyan-400" />
            <div>
              <h1 className="text-lg font-semibold tracking-tight">DermaFair AI</h1>
              <p className="text-xs text-slate-400">
                Multimodal Skin Disease Classification & Fairness Intelligence (Research Prototype)
              </p>
            </div>
          </div>

          <nav className="flex flex-wrap gap-2" aria-label="Primary">
            {(
              [
                ['overview', 'Overview', Activity],
                ['analyze', 'Image Analysis', Upload],
                ['fairness', 'Fairness', Scale],
                ['analytics', 'Analytics', BarChart3],
                ['datasets', 'Datasets', Database],
                ['master', 'Master Model', Cpu],
              ] as const
            ).map(([id, label, Icon]) => (
              <button
                key={id}
                onClick={() => setTab(id)}
                className={`px-3 py-1.5 rounded-lg text-sm font-medium flex items-center gap-1.5 transition ${
                  tab === id
                    ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40'
                    : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800'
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
          <div className="p-4 rounded-xl bg-rose-950/60 border border-rose-700/50 text-sm text-rose-200">
            {apiError}
          </div>
        )}

        {tab === 'overview' && (
          <section className="space-y-6">
            <div className="grid md:grid-cols-3 gap-4">
              <div className="p-4 rounded-xl bg-slate-900 border border-slate-800">
                <p className="text-xs text-slate-400 uppercase">Active Platform Model</p>
                <p className="text-xl font-bold mt-1 font-mono text-cyan-300">
                  {apiLoading ? 'Loading...' : masterModel?.master_model_name ?? 'Unavailable'}
                </p>
                <p className="text-xs text-slate-400 mt-1">
                  {masterModel
                    ? `${masterModel.selected_architecture} | ${masterModel.num_classes ?? '—'} classes | ${masterModel.model_size_mb} MB`
                    : 'Waiting for backend'}
                </p>
              </div>
              <div className="p-4 rounded-xl bg-slate-900 border border-slate-800">
                <p className="text-xs text-slate-400 uppercase">Active Training Dataset</p>
                <p className="text-xl font-bold mt-1 font-mono text-emerald-300">
                  {apiLoading ? 'Loading...' : masterModel?.dataset ?? 'Unavailable'}
                </p>
                <p className="text-xs text-slate-400 mt-1">
                  {masterModel
                    ? `Top-1: ${(masterModel.test_accuracy * 100).toFixed(1)}% | Top-5: ${masterModel.test_top5_accuracy != null ? `${(masterModel.test_top5_accuracy * 100).toFixed(1)}%` : '—'}`
                    : '—'}
                </p>
              </div>
              <div className="p-4 rounded-xl bg-slate-900 border border-slate-800">
                <p className="text-xs text-slate-400 uppercase">Registered Datasets</p>
                <p className="text-2xl font-bold mt-1">{apiLoading ? '—' : datasets.length}</p>
                <p className="text-xs text-slate-400 mt-1">
                  Public dermatology & fairness benchmarks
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
              <div className="p-3 rounded-lg bg-slate-950 border border-slate-800 text-xs text-slate-300">
                Active Model:{' '}
                <span className="font-mono text-cyan-300">
                  {masterModel?.master_model_name ?? 'dermafair_master_114_v1'}
                </span>{' '}
                ({masterModel?.selected_architecture ?? 'densenet121'},{' '}
                {masterModel?.num_classes ?? 117} classes)
              </div>

              <div>
                <label htmlFor="lesion-upload" className="block text-xs text-slate-400 mb-1">
                  Upload skin lesion image (JPG, JPEG, PNG, WebP, max 10 MB)
                </label>
                <input
                  id="lesion-upload"
                  name="file"
                  type="file"
                  accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp"
                  onChange={handleFileChange}
                  className="block w-full text-sm text-slate-300 file:mr-4 file:py-2 file:px-4 file:rounded-lg file:border-0 file:bg-cyan-600 file:text-white hover:file:bg-cyan-500"
                />
              </div>

              {previewUrl && (
                <img
                  src={previewUrl}
                  alt="Uploaded skin lesion preview"
                  className="w-48 h-48 object-cover rounded-lg border border-slate-700"
                />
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
                className="px-4 py-2 rounded-lg bg-cyan-600 hover:bg-cyan-500 disabled:opacity-50 text-sm font-medium"
              >
                {predictLoading ? 'Analyzing...' : 'Run Experimental Analysis'}
              </button>

              {predictError && <p className="text-sm text-rose-400">{predictError}</p>}
            </div>

            <div className="p-5 rounded-xl bg-slate-900 border border-slate-800 space-y-4">
              <h2 className="text-base font-semibold flex items-center gap-2">
                <Eye className="w-4 h-4 text-cyan-400" />
                Prediction & Reliability Explanation
              </h2>

              {!prediction ? (
                <p className="text-sm text-slate-400">Upload an image and run analysis to view results.</p>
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

        {tab === 'fairness' && (
          <section className="p-5 rounded-xl bg-slate-900 border border-slate-800 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <h2 className="text-base font-semibold">
                Skin-Tone Subgroup Fairness ({activeFairness?.architecture ?? 'N/A'})
              </h2>
              <div className="flex flex-wrap items-center gap-3 w-full sm:w-auto min-w-0">
                {fairnessModels.length > 0 && (
                  <select
                    id="fairness-model-select"
                    name="fairness_model"
                    aria-label="Select evaluated model for fairness"
                    value={selectedFairnessIdx}
                    onChange={(e) => setSelectedFairnessIdx(Number(e.target.value))}
                    className="w-full sm:w-auto max-w-full min-w-0 bg-slate-950 border border-slate-700 rounded-lg px-3 py-1.5 text-xs"
                  >
                    {fairnessModels.map((m, idx) => (
                      <option key={`${m.architecture}-${idx}`} value={idx}>
                        {m.architecture} ({m.dataset})
                      </option>
                    ))}
                  </select>
                )}
                {activeFairness && (
                  <span className="text-xs px-2.5 py-1 rounded-full bg-slate-800 text-slate-300">
                    Max-Min Recall Gap: {activeFairness.fairness.max_min_recall_gap}
                  </span>
                )}
              </div>
            </div>

            {fairnessChartData.length === 0 ? (
              <p className="text-sm text-slate-400">No subgroup fairness annotations available.</p>
            ) : (
              <>
                <div className="h-72">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={fairnessChartData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis dataKey="group" stroke="#94a3b8" />
                      <YAxis stroke="#94a3b8" domain={[0, 1]} />
                      <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155' }} />
                      <Legend />
                      <Bar dataKey="accuracy" name="Accuracy" fill="#22d3ee" />
                      <Bar dataKey="recall" name="Macro Recall" fill="#818cf8" />
                      <Bar dataKey="ece" name="ECE (lower=better)" fill="#f59e0b" />
                    </BarChart>
                  </ResponsiveContainer>
                </div>

                <div className="overflow-x-auto">
                  <table className="w-full text-sm text-left">
                    <thead className="text-xs text-slate-400 border-b border-slate-800">
                      <tr>
                        <th className="py-2 pr-4">Subgroup</th>
                        <th className="py-2 pr-4">Samples</th>
                        <th className="py-2 pr-4">Accuracy (95% Wilson CI)</th>
                        <th className="py-2 pr-4">Macro Recall</th>
                        <th className="py-2 pr-4">Macro F1</th>
                        <th className="py-2 pr-4">ECE</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800">
                      {Object.entries(activeFairness.fairness.subgroups).map(([grp, m]) => (
                        <tr key={grp}>
                          <td className="py-2 pr-4 font-mono text-cyan-300">{grp}</td>
                          <td className="py-2 pr-4">{m.sample_count}</td>
                          <td className="py-2 pr-4">
                            {(m.accuracy * 100).toFixed(1)}% ({(m.accuracy_ci_95[0] * 100).toFixed(1)}%–{(m.accuracy_ci_95[1] * 100).toFixed(1)}%)
                          </td>
                          <td className="py-2 pr-4">{(m.recall_macro * 100).toFixed(1)}%</td>
                          <td className="py-2 pr-4">{(m.f1_macro * 100).toFixed(1)}%</td>
                          <td className="py-2 pr-4">{m.ece.toFixed(4)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </>
            )}
          </section>
        )}

        {tab === 'datasets' && (
          <section className="p-5 rounded-xl bg-slate-900 border border-slate-800 space-y-4">
            <h2 className="text-base font-semibold">Registered Datasets & Provenance</h2>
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
                  {datasets.map((d) => (
                    <tr key={d.dataset_id}>
                      <td className="py-2.5 pr-4 font-medium text-cyan-300">{d.name}</td>
                      <td className="py-2.5 pr-4">{d.modality}</td>
                      <td className="py-2.5 pr-4">{d.approx_images}</td>
                      <td className="py-2.5 pr-4">{d.skin_tone_annotations}</td>
                      <td className="py-2.5 pr-4">{d.license}</td>
                      <td className="py-2.5 pr-4 font-mono text-xs">{d.download_status}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        )}

        {tab === 'analytics' && (
          <section className="space-y-6">
            <div className="p-5 rounded-xl bg-slate-900 border border-slate-800 space-y-4">
              <div>
                <h2 className="text-base font-semibold">Model Performance & Benchmark Comparison</h2>
                <p className="text-xs text-slate-400">
                  Real held-out metrics from the deployed Master Model and Colab T4 experiments (Top-1, Balanced Acc, Macro F1 in %).
                </p>
              </div>
              {analytics && analytics.comparison.length > 0 ? (
                <div className="h-72 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={analytics.comparison}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis dataKey="name" stroke="#94a3b8" tick={{ fontSize: 11 }} />
                      <YAxis domain={[0, 100]} stroke="#94a3b8" tick={{ fontSize: 11 }} />
                      <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: 12 }} />
                      <Legend />
                      <Bar dataKey="top1" name="Top-1 %" fill="#22d3ee" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="balanced_acc" name="Balanced Acc %" fill="#34d399" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="macro_f1" name="Macro F1 %" fill="#a78bfa" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <p className="text-sm text-slate-400">No analytics comparison data available.</p>
              )}
            </div>

            <div className="p-5 rounded-xl bg-slate-900 border border-slate-800 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-base font-semibold">Subgroup Calibration Error (ECE — lower is better)</h2>
                  <p className="text-xs text-slate-400">Subgroups with n &lt; 30 are flagged as underpowered with wider confidence intervals.</p>
                </div>
                {analytics?.max_min_recall_gap != null && (
                  <span className="px-2.5 py-1 rounded bg-slate-800 text-xs text-cyan-300 font-mono">
                    Max-Min Recall Gap: {analytics.max_min_recall_gap.toFixed(4)}
                  </span>
                )}
              </div>
              {analytics && analytics.calibration.length > 0 ? (
                <>
                  <div className="h-64 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={analytics.calibration}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                        <XAxis dataKey="subgroup" stroke="#94a3b8" tick={{ fontSize: 11 }} />
                        <YAxis stroke="#94a3b8" tick={{ fontSize: 11 }} />
                        <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: 12 }} />
                        <Bar dataKey="ece" name="ECE" fill="#f59e0b" radius={[4, 4, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                  <div className="flex flex-wrap gap-2 text-xs">
                    {analytics.calibration.map((c) => (
                      <span
                        key={c.subgroup}
                        className={`px-2.5 py-1 rounded border ${
                          c.low_power
                            ? 'bg-amber-950/50 border-amber-700/60 text-amber-300'
                            : 'bg-slate-950 border-slate-800 text-slate-300'
                        }`}
                      >
                        {c.subgroup}: n={c.sample_count} (ECE {c.ece}){c.low_power ? ' — low power' : ''}
                      </span>
                    ))}
                  </div>
                </>
              ) : (
                <p className="text-sm text-slate-400">No calibration data available.</p>
              )}
            </div>
          </section>
        )}

        {tab === 'master' && (
          <section className="p-5 rounded-xl bg-slate-900 border border-slate-800 space-y-4">
            <h2 className="text-base font-semibold">Master Model Card & Verification Metrics</h2>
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
            {benchmarks.length > 0 && (
              <div className="pt-4 border-t border-slate-800 space-y-3">
                <h3 className="text-sm font-semibold text-cyan-300">Verified Colab T4 Research Benchmarks (Reference Only)</h3>
                <div className="grid md:grid-cols-2 gap-4 text-sm">
                  {benchmarks.map((b, i) => (
                    <div key={i} className="p-4 rounded-lg bg-slate-950 border border-slate-800 space-y-1.5">
                      <p className="font-medium text-slate-100">{b.track}</p>
                      <p className="text-xs text-slate-400">Backbone: <span className="font-mono text-slate-200">{b.backbone}</span>{b.n_test != null ? ` | Test n=${b.n_test}` : ''}</p>
                      <p className="text-xs text-slate-300">
                        Top-1: <span className="text-emerald-400">{b.top1_accuracy != null ? `${(b.top1_accuracy * 100).toFixed(2)}%` : '—'}</span>
                        {' | '}Top-2: <span className="text-cyan-300">{b.top2_accuracy != null ? `${(b.top2_accuracy * 100).toFixed(2)}%` : '—'}</span>
                        {' | '}Top-3: <span className="text-cyan-300">{b.top3_accuracy != null ? `${(b.top3_accuracy * 100).toFixed(2)}%` : '—'}</span>
                      </p>
                      <p className="text-xs text-slate-400">
                        Bal Acc: {b.balanced_accuracy != null ? `${(b.balanced_accuracy * 100).toFixed(2)}%` : '—'}
                        {' | '}Macro F1: {b.macro_f1 != null ? `${(b.macro_f1 * 100).toFixed(2)}%` : '—'}
                        {' | '}ECE: {b.ece ?? '—'}
                        {b.fairness?.max_min_recall_gap != null ? ` | Recall Gap: ${b.fairness.max_min_recall_gap}` : ''}
                      </p>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </section>
        )}
      </main>
    </div>
  )
}
