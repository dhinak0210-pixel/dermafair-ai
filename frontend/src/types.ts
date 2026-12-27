export type Tab = 'overview' | 'analyze' | 'datasets' | 'master'

export interface ModelSummary {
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

export interface MasterModelInfo {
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

export interface DatasetRow {
  dataset_id: string
  name: string
  official_source: string
  modality: string
  approx_images: string
  skin_tone_annotations: string
  license: string
  download_status: string
}

export interface PredictionResult {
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

export interface HistoryItem {
  id: string
  filename: string
  timestamp: string
  result: PredictionResult
}
