import React, { useEffect, useState } from 'react'
import {
  Activity,
  AlertTriangle,
  Brain,
  CheckCircle2,
  Eye,
  Upload,
} from 'lucide-react'

type Tab = 'overview' | 'analyze'

interface DiseaseMetric {
  disease: string
  precision: number
  recall: number
  f1_score: number
  support: number
  predicted_count: number
}

interface ModelSummary {
  architecture: string
  dataset: string
  is_synthetic: boolean
  test_samples: number
  accuracy: number
  balanced_accuracy: number
  macro_f1: number
  roc_auc_ovr: number
  ece: number
  confusion_matrix?: number[][]
  per_class_metrics?: DiseaseMetric[]
  disease_fairness?: Record<string, Record<string, { sample_count: number; recall: number }>>
  fairness: {
    max_min_recall_gap: number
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
  gradcam_base64?: string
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
  const [masterModel, setMasterModel] = useState<{
    selected_architecture: string
    test_macro_f1: number
    test_accuracy: number
    model_size_mb: number
  } | null>(null)
  const [datasets, setDatasets] = useState<
    Array<{ dataset_id: string; name: string; license: string; download_status: string; approx_images: string }>
  >([])
  const [file, setFile] = useState<File | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [prediction, setPrediction] = useState<PredictionResult | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    fetch('/api/v1/overview')
      .then((r) => r.json())
      .then((data) => {
        if (data.models) setModels(data.models)
      })
      .catch(() => {
        /* backend may not be running in static preview */
      })
    fetch('/api/v1/master-model')
      .then((r) => r.json())
      .then((data) => {
        if (data.master_model) setMasterModel(data.master_model)
      })
      .catch(() => {})
    fetch('/api/v1/datasets')
      .then((r) => r.json())
      .then((data) => {
        if (data.datasets) setDatasets(data.datasets)
      })
      .catch(() => {})
  }, [])

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0] ?? null
    setFile(f)
    setPrediction(null)
    setError(null)
    if (f) setPreviewUrl(URL.createObjectURL(f))
  }

  const handlePredict = async () => {
    if (!file) return
    setLoading(true)
    setError(null)
    try {
      const form = new FormData()
      form.append('file', file)
      form.append('model_name', 'dermafair_master_v1')
      const res = await fetch('/api/v1/predict', { method: 'POST', body: form })
      const data = await res.json()
      if (!res.ok) {
        setError(data.detail || 'Prediction failed')
      } else {
        setPrediction(data)
      }
    } catch {
      setError('Could not reach backend API. Ensure FastAPI is running on port 8000.')
    } finally {
      setLoading(false)
    }
  }

  const activeModel = models[0]
  const fairnessChartData = activeModel
    ? Object.entries(activeModel.fairness.subgroups).map(([group, m]) => ({
        group,
        accuracy: m.accuracy,
        f1: m.f1_macro,
        ece: m.ece,
        samples: m.sample_count,
      }))
    : []

  const diseaseMetrics = activeModel?.per_class_metrics ?? []
  const diseaseFairness = activeModel?.disease_fairness ?? {}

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
                Multimodal Skin Disease Classification & Fairness Intelligence
              </p>
            </div>
          </div>

          <nav className="flex gap-2" aria-label="Primary">
            {(
              [
                ['overview', 'Overview', Activity],
                ['analyze', 'Image Analysis', Upload],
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
        {tab === 'overview' && (
          <section className="space-y-6">
            <div className="grid md:grid-cols-3 gap-4">
              <div className="p-4 rounded-xl bg-slate-900 border border-slate-800">
                <p className="text-xs text-slate-400 uppercase">Active Platform Model</p>
                <p className="text-2xl font-bold mt-1 font-mono text-cyan-300">dermafair_master_v1</p>
                <p className="text-xs text-slate-500 mt-1">Unified from all 10 fine-tuned models</p>
              </div>
              <div className="p-4 rounded-xl bg-slate-900 border border-slate-800">
                <p className="text-xs text-slate-400 uppercase">Master Model</p>
                <p className="text-2xl font-bold mt-1 font-mono text-cyan-300">
                  {masterModel?.selected_architecture ?? 'N/A'}
                </p>
                <p className="text-xs text-slate-500 mt-1">
                  {masterModel ? `${masterModel.model_size_mb} MB | Test F1: ${(masterModel.test_macro_f1 * 100).toFixed(1)}%` : 'Run training'}
                </p>
              </div>
              <div className="p-4 rounded-xl bg-slate-900 border border-slate-800">
                <p className="text-xs text-slate-400 uppercase">Verified Datasets</p>
                <p className="text-2xl font-bold mt-1">{datasets.length}</p>
                <p className="text-xs text-slate-500 mt-1">Demo Synthetic active locally</p>
              </div>
            </div>

            <div className="p-5 rounded-xl bg-slate-900 border border-slate-800">
              <h2 className="text-base font-semibold mb-3">Evaluated Models (Actual Test Split)</h2>
              {models.length === 0 ? (
                <p className="text-sm text-slate-400">
                  No evaluation summary found yet. Run <code>make train-demo</code> to train and evaluate models.
                </p>
              ) : (
                <div className="overflow-x-auto">
                  <table className="w-full text-sm text-left">
                    <thead className="text-xs text-slate-400 border-b border-slate-800">
                      <tr>
                        <th className="py-2 pr-4">Architecture</th>
                        <th className="py-2 pr-4">Dataset</th>
                        <th className="py-2 pr-4">Accuracy</th>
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
                Active Model: <span className="font-mono text-cyan-300">dermafair_master_v1</span> (10-Model Distilled Master Model)
              </div>

              <div>
                <label htmlFor="lesion-upload" className="block text-xs text-slate-400 mb-1">
                  Upload Image (All Image Formats: JPG, PNG, WebP, BMP, TIFF, GIF, etc.)
                </label>
                <input
                  id="lesion-upload"
                  name="file"
                  type="file"
                  accept="image/*"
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

              <button
                onClick={handlePredict}
                disabled={!file || loading}
                className="px-4 py-2 rounded-lg bg-cyan-600 hover:bg-cyan-500 disabled:opacity-50 text-sm font-medium"
              >
                {loading ? 'Analyzing...' : 'Run Experimental Analysis'}
              </button>

              {error && <p className="text-sm text-rose-400">{error}</p>}
            </div>

            <div className="p-5 rounded-xl bg-slate-900 border border-slate-800 space-y-4">
              <h2 className="text-base font-semibold flex items-center gap-2">
                <Eye className="w-4 h-4 text-cyan-400" />
                Prediction & Grad-CAM Explanation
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
                  <div className="flex items-center gap-2 text-xs">
                    <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                    <span>
                      Quality: {prediction.quality?.width}x{prediction.quality?.height} | Blur:{' '}
                      {prediction.quality?.blur_score} | Brightness: {prediction.quality?.brightness}
                    </span>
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
          </section>
        )}
      </main>
    </div>
  )
}
