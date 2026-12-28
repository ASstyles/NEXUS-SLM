export type MainTab =
  | 'overview'
  | 'analyze'
  | 'benchmark'
  | 'experiments'
  | 'error_analysis'
  | 'registry'
  | 'monitoring';

export type BenchmarkSubTab = 'comparison' | 'quantization' | 'efficiency' | 'cost';

export type ExperimentSubTab =
  | 'leaderboard'
  | 'group_a'
  | 'group_b'
  | 'group_c'
  | 'scorecard';

export type LanguageFilter = 'all' | 'english' | 'hinglish' | 'hindi';

export interface TriageResult {
  category: string;
  priority: string;
  language: string;
  requires_human: boolean;
  confidence: number | null;
  latency_ms: number;
  model_version: string;
  raw_output?: string;
  inference_mode?: string;
  inference_backend?: string;
  is_trained_model?: boolean;
  confidence_status?: string;
  escalation_reason?: string;
  safety_risk_tier?: string;
  deterministic_escalation?: boolean;
  semantic_risk_flag?: boolean;
  semantic_risk_score?: number | null;
  semantic_risk_category?: string | null;
  semantic_risk_status?: string;
  priority_context_status?: string;
  request_id?: string;
  calibrated_confidence?: number | null;
}

export interface HistoryItem {
  id: string;
  timestamp: string;
  ticket: string;
  result: TriageResult;
}

export interface GpuInfo {
  name: string;
  total_vram_gb: number;
}

export interface HardwareInfo {
  device?: string;
  cpu_count?: number;
  ram_total_gb?: number;
  gpus?: GpuInfo[];
}

export interface RateLimiterStatus {
  backend?: string;
  mode?: string;
  healthy?: boolean;
  degraded?: boolean;
  fail_closed?: boolean;
  rate_limit_rejections_total?: number;
}

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  model_version: string;
  inference_mode: string;
  inference_backend?: string;
  is_trained_model?: boolean;
  hardware?: HardwareInfo;
  rate_limiter?: RateLimiterStatus;
}

export interface ModelInfoResponse {
  active_version: string;
  base_model: string;
  quantization: string;
  model_hash: string;
  deployment_status: string;
  dataset_version: string;
  metrics?: Record<string, unknown>;
}

export interface TelemetryStats {
  total_requests?: number;
  error_rate?: number;
  human_escalation_rate?: number;
  mean_latency_ms?: number;
  latency_percentiles?: {
    p50?: number;
    p95?: number;
  };
  json_validity_rate?: number;
  languages?: Record<string, number>;
}

export interface ExperimentRun {
  run_name: string;
  params?: {
    dataset_size?: number | string;
    lora_r?: number | string;
    lora?: { r?: number | string };
    learning_rate?: number | string;
    trainable_parameters?: number;
    epochs?: number | string;
    train_loss?: number | string;
    eval_loss?: number | string;
  };
  metrics?: {
    macro_f1?: number;
    category_f1?: number;
    priority_f1?: number;
    json_validity_rate?: number;
    latency_p95_ms?: number;
    train_duration_sec?: number;
    peak_ram_mb?: number;
  };
}

export interface RegistryModel {
  version: string;
  base_model: string;
  quantization: string;
  deployment_status?: string;
  status?: string;
  lifecycle_stage?: string;
  selection_rationale?: string;
  evaluation_results?: {
    macro_f1?: number;
    json_validity_rate?: number;
  };
  hardware_benchmark?: {
    latency_p95_ms?: number;
  };
}

export interface ErrorCause {
  rank?: number;
  cause: string;
  pct?: string;
  percentage?: string;
}

export interface HardestCategory {
  category: string;
  error_count: number;
}

export interface ErrorReport {
  status?: string;
  top_causes?: ErrorCause[];
  hardest_categories?: HardestCategory[];
}

export interface ScorecardDimension {
  id: string;
  name: string;
  weight: number;
}

export interface ScorecardCandidate {
  name: string;
  dimension_scores?: Record<string, number | string>;
}

export interface Scorecard {
  status?: string;
  selected_candidate?: {
    configuration?: {
      model?: string;
      lora_r?: number | string;
    };
    decision_rationale?: string;
    composite_score?: number;
  };
  candidates?: ScorecardCandidate[];
  dimensions?: ScorecardDimension[];
}

export interface QuantizationFormatRow {
  precision: string;
  model_size_mb?: number;
  macro_f1?: number;
  json_validity_rate?: number;
  latency_p95_ms?: number;
  throughput_req_per_sec?: number;
  status?: string;
}

export interface QuantizationData {
  status?: string;
  formats_benchmarked?: QuantizationFormatRow[];
  hardware_limited_formats?: QuantizationFormatRow[];
}

export interface LatencyData {
  status?: string;
  total_request_latency?: {
    p95_ms?: number;
  };
}

export interface BenchmarkV2RunEntry {
  experiment_id: string;
  locked_test_clean?: {
    raw_category?: { accuracy?: number; macro_f1?: number };
    raw_priority?: { accuracy?: number; macro_f1?: number };
    raw_language?: { accuracy?: number };
    safety_policy?: { critical_recall?: number; overall_escalation_rate?: number };
  };
}

export interface BaselineLadderEntry {
  category_macro_f1_mean?: number;
  category_macro_f1?: number;
  category_accuracy_mean?: number;
  category_accuracy?: number;
  priority_macro_f1_mean?: number;
  priority_macro_f1?: number;
  full_backbone_latency_p95_ms?: number;
  latency_p95_ms?: number;
}

export interface RuntimeBenchmarkRow {
  runtime?: string;
  runtime_name?: string;
  id?: string;
  probe_cat_accuracy_v2?: number;
  probe_cat_accuracy?: number;
  probe_cat_accuracy_seed42?: number;
  probe_n?: number;
  weight_disk_mb?: number;
  artifact_size_mb?: number;
  json_validity_rate?: number;
  latency_p95_ms?: number;
  throughput_req_per_sec?: number;
  status?: string;
  note?: string;
}

export interface LiveConcurrencyRow {
  concurrency: number;
  requests?: number;
  total_requests?: number;
  status_counts?: Record<string, number>;
  failed_requests?: number;
  throughput_req_per_sec?: number;
  latency_p50_ms?: number;
  p50_ms?: number;
  latency_p95_ms?: number;
  p95_ms?: number;
}

export interface MultilingualHeuristicSummaryItem {
  count?: number;
  category_accuracy?: number;
  language_detection_accuracy: number;
  escalation_agreement: number;
}

export interface HeuristicCanonicalReport {
  metadata?: { sha256?: string };
  category_metrics?: { accuracy?: number; macro_f1?: number };
  priority_metrics?: { accuracy?: number; macro_f1?: number };
  language_metrics?: {
    overall_accuracy?: number;
    breakdown?: {
      english?: { accuracy?: number; support?: number };
      hinglish?: { accuracy?: number; support?: number };
      hindi?: { accuracy?: number; support?: number };
    };
  };
  critical_safety_metrics?: { critical_recall?: number };
  escalation_metrics?: { overall_escalation_rate?: number };
  latency_ms?: { p50?: number; p95?: number };
}

export interface ShadowHealthResponse {
  status: string;
  shadow_mode: boolean;
  customer_action_blocked: boolean;
  pii_redaction_enabled: boolean;
}

export interface ShadowAuditVerifyResponse {
  environment_mode: string;
  customer_action_blocked: boolean;
  audit_chain: {
    valid: boolean;
    audit_entries?: number;
    predictions?: number;
    reviews?: number;
    broken_at_index?: number;
  };
}

export interface ShadowMetricsResponse {
  environment_mode: string;
  authorization_granted: boolean;
  deployment_status: string;
  model_version: string;
  dataset_version: string;
  customer_action_blocked: boolean;
  last_processed_at?: string | null;
  hmac_persistence?: {
    is_persistent: boolean;
    salt_source: string;
    key_version: string;
  };
  counts?: {
    total_ingested?: number;
    authorized_requests?: number;
    processed_success?: number;
    escalations_logged?: number;
    errors?: number;
    timeouts?: number;
  };
  per_environment_prediction_counts?: Record<string, number>;
  failed_inference_rate?: number | null;
  latency_ms?: {
    sample_count?: number;
    p50?: number | null;
    p95?: number | null;
    p99?: number | null;
  };
  confidence_distribution?: {
    scored_count?: number;
    mean?: number | null;
    mean_uncertainty?: number | null;
    buckets?: Record<string, number>;
  };
  human_review?: {
    reviews_logged?: number;
    pending_review_backlog?: number;
    human_override_rate?: number | null;
  };
}

export interface DatasetV5ManifestSummary {
  schema_version?: string;
  populations?: {
    natural_total?: number;
    multilingual_total?: number;
    challenge_total?: number;
    grand_total_unique?: number;
  };
  leakage_audit?: {
    leakage_free?: boolean;
  };
}

export interface ResearchV5LadderRow {
  status?: string;
  encoder_repo?: string | null;
  hf_resolved_revision?: string | null;
  total_params?: number | null;
  train_seconds?: number | null;
  peak_vram_mb?: number | null;
  model_disk_mb?: number | null;
  cpu_p50_ms?: number | null;
  cpu_p95_ms?: number | null;
  v5_natural_macro_f1?: number | null;
  v5_natural_acc?: number | null;
  v5_natural_prio_f1?: number | null;
  v5_natural_ece?: number | null;
  v5_natural_aurc?: number | null;
  v5_natural_high_risk_recall?: number | null;
  v5_natural_critical_recall?: number | null;
  v5_natural_esc_fpr?: number | null;
  v5_unseen_org_macro_f1?: number | null;
  v5_future_time_macro_f1?: number | null;
  v5_multilingual_macro_f1?: number | null;
  v5_ml_real_public_macro_f1?: number | null;
  v5_ml_curated_macro_f1?: number | null;
  v5_challenge_macro_f1?: number | null;
}

export interface SafetyRedTeamV5Summary {
  overall_status?: string;
  adversarial_probes?: { total?: number; passed?: number; pass_rate?: number };
  negative_controls?: { total?: number; passed?: number; false_positive_rate?: number };
  fail_closed_and_privacy?: Record<string, boolean>;
}

export interface PilotMetricsSummary {
  pilot_state?: string;
  pilot_phase?: string;
  live_pilot_observations?: {
    production_tickets_ingested?: number;
    observation_days_elapsed?: number;
  };
  promotion_decision?: {
    status?: string;
    canary_rollout_permitted?: boolean;
  };
}

export interface CalibratedEnsembleV3Summary {
  exposure_disclosure?: string;
  target_multilingual_macro_f1?: number;
  val_selected_multiseed_winner?: string;
  candidates?: Record<string, {
    n_seeds?: number;
    ml_test_macro_f1?: { mean?: number; std_sample?: number };
    ml_test_ece?: { mean?: number; std_sample?: number };
    nat_test_macro_f1?: { mean?: number; std_sample?: number };
  }>;
}

export interface Onnx3WayLatencyV4Summary {
  ensembles_end_to_end_with_policy_and_json?: Record<string, {
    p50_ms?: number;
    p95_ms?: number;
    p99_ms?: number;
    passes_g6_cpu_150ms?: boolean;
    ml_test_macro_f1_s42?: number;
  }>;
}

export interface CommercialRightsLedgerSummary {
  overall_commercial_status?: string;
  legal_review_completed?: boolean;
  real_public_hi_hg_in_commercial_subset?: number;
  totals?: {
    excluded_non_commercial_sharealike?: number;
    excluded_license_unverified?: number;
  };
}

export interface SafetyTierEvalV3Summary {
  blind_independent_evaluation_completed?: boolean;
  tiers?: Array<{
    tier?: string;
    total_cases?: number;
    summary?: {
      tp?: number;
      fn?: number;
      fp?: number;
      tn?: number;
      critical_risk_recall?: number;
      false_positive_rate?: number | null;
    };
  }>;
}

export interface EvalSummary {
  canonical_v4_heuristic?: HeuristicCanonicalReport | null;
  canonical_v3_heuristic?: HeuristicCanonicalReport | null;
  heuristic_v2_synthetic?: HeuristicCanonicalReport | null;
  qwen_true_base?: {
    raw_model_metrics?: {
      category?: { accuracy?: number; macro_f1?: number };
      priority?: { accuracy?: number; macro_f1?: number };
      language?: { accuracy?: number };
    };
    policy_applied_metrics?: {
      escalation?: { critical_recall?: number; overall_escalation_rate?: number };
    };
    language_breakdown?: {
      english?: { raw_category_accuracy?: number };
      hindi?: { raw_category_accuracy?: number };
      hinglish?: { raw_category_accuracy?: number };
    };
  } | null;
  experiments_v2?: {
    runs?: BenchmarkV2RunEntry[];
    selected_best_val_experiment?: string;
    promotion_decision?: string;
  } | null;
  baseline_ladder?: {
    v4_baseline_ladder?: Record<string, BaselineLadderEntry>;
    v3_baseline_ladder?: Record<string, BaselineLadderEntry>;
  } | null;
  calibration_v2?: {
    locked_test_temperature_scaled?: { ece?: number; brier_score?: number };
    fitted_scalar_temperature?: number;
  } | null;
  multilingual_safety_v3?: {
    multilingual_end_to_end?: {
      heuristic_summary?: Record<string, MultilingualHeuristicSummaryItem>;
    };
  } | null;
  runtime_benchmarks_v2?: {
    benchmarks?: RuntimeBenchmarkRow[];
  } | null;
  distributed_reliability?: {
    live_uvicorn_http_audit?: {
      live_http_concurrency_benchmarks?: LiveConcurrencyRow[];
    };
  } | null;
  human_eval_v2_status?: {
    status?: string;
    counts?: { sealed_final_eval_ready?: number; paired_blind_annotations?: number; target_minimum_sealed?: number };
  } | null;
  dataset_v5_manifest?: DatasetV5ManifestSummary | null;
  research_v5_status?: {
    artifacts?: Record<string, string>;
  } | null;
  research_v5_classical?: Record<string, {
    cpu_latency_p95_ms?: number | null;
    splits?: Record<string, { metrics?: Record<string, unknown> }>;
  }> | null;
  research_v5_neural?: Record<string, {
    status?: string;
    model_disk_mb?: number | null;
    peak_vram_mb?: number | null;
    cpu_benchmark?: { warm_p95_ms?: number | null };
    splits?: Record<string, { metrics?: Record<string, unknown> }>;
  }> | null;
  research_v5_statistical?: {
    best_backbone?: string;
    ladder_summary?: Record<string, ResearchV5LadderRow>;
  } | null;
  safety_red_team_v5?: SafetyRedTeamV5Summary | null;
  calibrated_ensemble_v3?: CalibratedEnsembleV3Summary | null;
  safety_tier_eval_v3?: SafetyTierEvalV3Summary | null;
  onnx_3way_ensemble_latency_v4?: Onnx3WayLatencyV4Summary | null;
  commercial_rights_ledger?: CommercialRightsLedgerSummary | null;
  pilot_metrics?: PilotMetricsSummary | null;
  manifest_integrity?: {
    verified?: boolean;
    dataset_v5_manifest_sha256?: string | null;
  } | null;
}
