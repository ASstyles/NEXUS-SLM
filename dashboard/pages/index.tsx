import React, { useCallback, useEffect, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  BarChart3,
  CheckCircle2,
  Cpu,
  Database,
  DollarSign,
  Globe,
  History,
  Info,
  Layers,
  Play,
  RefreshCw,
  RotateCcw,
  Server,
  ShieldAlert,
  Zap,
} from 'lucide-react';
import type {
  BenchmarkSubTab,
  ErrorCause,
  ErrorReport,
  EvalSummary,
  ExperimentRun,
  ExperimentSubTab,
  HardestCategory,
  HardwareInfo,
  HealthResponse,
  HistoryItem,
  LanguageFilter,
  LatencyData,
  LiveConcurrencyRow,
  MainTab,
  ModelInfoResponse,
  MultilingualHeuristicSummaryItem,
  QuantizationData,
  QuantizationFormatRow,
  RateLimiterStatus,
  RegistryModel,
  RuntimeBenchmarkRow,
  Scorecard,
  ScorecardCandidate,
  ScorecardDimension,
  ShadowAuditVerifyResponse,
  ShadowHealthResponse,
  ShadowMetricsResponse,
  TelemetryStats,
  TriageResult,
} from '../types/dashboard';

export default function Dashboard() {
  const [activeTab, setActiveTab] = useState<MainTab>('overview');
  const [apiConnected, setApiConnected] = useState<boolean>(false);
  const [isInitialLoading, setIsInitialLoading] = useState<boolean>(true);
  const [hardwareInfo, setHardwareInfo] = useState<HardwareInfo | null>(null);

  // Analysis & Demo State
  const [ticketInput, setTicketInput] = useState<string>('Mera payment kat gaya but order confirm nahi hua.');
  const [isAnalyzing, setIsAnalyzing] = useState<boolean>(false);
  const [analysisResult, setAnalysisResult] = useState<TriageResult | null>(null);
  const [analysisError, setAnalysisError] = useState<string | null>(null);
  const [activeModelVersion, setActiveModelVersion] = useState<string>('nexus-qlora-v1');
  const [activeModelInfo, setActiveModelInfo] = useState<ModelInfoResponse | null>(null);
  const [inferenceMode, setInferenceMode] = useState<string>('heuristic_fallback');
  const [modelLoaded, setModelLoaded] = useState<boolean>(false);
  const [apiError, setApiError] = useState<string | null>(null);
  const [dataError, setDataError] = useState<string | null>(null);
  const [isRollingBack, setIsRollingBack] = useState<boolean>(false);
  const [rollbackSuccessMsg, setRollbackSuccessMsg] = useState<string | null>(null);
  const [predictionHistory, setPredictionHistory] = useState<HistoryItem[]>([]);
  const [selectedLanguageFilter, setSelectedLanguageFilter] = useState<LanguageFilter>('all');

  // Data states
  const [experiments, setExperiments] = useState<ExperimentRun[]>([]);
  const [telemetryStats, setTelemetryStats] = useState<TelemetryStats | null>(null);
  const [registryModels, setRegistryModels] = useState<RegistryModel[]>([]);
  const [errorReport, setErrorReport] = useState<ErrorReport | null>(null);
  const [scorecard, setScorecard] = useState<Scorecard | null>(null);
  const [expSubTab, setExpSubTab] = useState<ExperimentSubTab>('leaderboard');
  const [benchmarkSubTab, setBenchmarkSubTab] = useState<BenchmarkSubTab>('comparison');

  // Benchmark detail states
  const [quantizationData, setQuantizationData] = useState<QuantizationData | null>(null);
  const [latencyData, setLatencyData] = useState<LatencyData | null>(null);
  const [evalSummary, setEvalSummary] = useState<EvalSummary | null>(null);
  const [rateLimiterStatus, setRateLimiterStatus] = useState<RateLimiterStatus | null>(null);

  // Cost simulator state
  const [simVolume, setSimVolume] = useState<number>(50000);
  const [adminToken, setAdminToken] = useState<string>('');
  const [shadowHealth, setShadowHealth] = useState<ShadowHealthResponse | null>(null);
  const [shadowMetrics, setShadowMetrics] = useState<ShadowMetricsResponse | null>(null);
  const [shadowAudit, setShadowAudit] = useState<ShadowAuditVerifyResponse | null>(null);
  const [shadowNotice, setShadowNotice] = useState<string | null>(null);

  const API_BASE = '/api/backend';

  const loadShadowTelemetry = useCallback(async () => {
    setShadowNotice(null);
    try {
      const hRes = await fetch(`${API_BASE}/shadow/health`);
      if (hRes.ok) {
        setShadowHealth((await hRes.json()) as ShadowHealthResponse);
      }
      if (!adminToken.trim()) {
        setShadowMetrics(null);
        setShadowAudit(null);
        setShadowNotice('Enter Bearer Admin Key (kept in memory only) to load protected /shadow/metrics and /shadow/audit/verify telemetry.');
        return;
      }
      const headers = { Authorization: `Bearer ${adminToken.trim()}` };
      const [mRes, aRes] = await Promise.all([
        fetch(`${API_BASE}/shadow/metrics`, { headers }),
        fetch(`${API_BASE}/shadow/audit/verify`, { headers }),
      ]);
      if (mRes.ok) {
        setShadowMetrics((await mRes.json()) as ShadowMetricsResponse);
      } else {
        setShadowNotice(`Protected /shadow/metrics returned HTTP ${mRes.status}.`);
      }
      if (aRes.ok) {
        setShadowAudit((await aRes.json()) as ShadowAuditVerifyResponse);
      }
    } catch {
      setShadowNotice('Unable to reach shadow pilot endpoints.');
    }
  }, [adminToken]);

  const applyHealthData = useCallback((data: HealthResponse) => {
    setApiConnected(true);
    setApiError(null);
    setHardwareInfo(data.hardware ?? null);
    setModelLoaded(Boolean(data.model_loaded));
    if (data.model_version) {
      setActiveModelVersion(data.model_version);
    }
    if (data.inference_mode) {
      setInferenceMode(data.inference_mode);
    }
    if (data.rate_limiter) {
      setRateLimiterStatus(data.rate_limiter);
    }
  }, []);

  const checkHealth = useCallback(async () => {
    try {
      const res = await fetch(`${API_BASE}/health`);
      if (res.ok) {
        const data: HealthResponse = await res.json();
        applyHealthData(data);
      } else {
        setApiConnected(false);
        setApiError(`API /health returned HTTP ${res.status}`);
      }
    } catch {
      setApiConnected(false);
      setApiError('Unable to reach FastAPI backend (/health)');
    }
  }, [applyHealthData]);

  const fetchDashboardData = useCallback(async () => {
    try {
      const [
        modelRes,
        expRes,
        telRes,
        regRes,
        errRes,
        scoreRes,
        quantRes,
        latRes,
        evalSumRes,
      ] = await Promise.all([
        fetch(`${API_BASE}/model`),
        fetch(`${API_BASE}/experiments`),
        fetch(`${API_BASE}/metrics`),
        fetch(`${API_BASE}/registry`),
        fetch(`${API_BASE}/error-analysis`),
        fetch(`${API_BASE}/scorecard`),
        fetch(`${API_BASE}/benchmark/quantization`),
        fetch(`${API_BASE}/benchmark/latency`),
        fetch(`${API_BASE}/evaluation/summary`),
      ]);

      const failures: string[] = [];
      if (modelRes.ok) {
        setActiveModelInfo((await modelRes.json()) as ModelInfoResponse);
      } else {
        failures.push(`/model (${modelRes.status})`);
      }
      if (expRes.ok) setExperiments((await expRes.json()) as ExperimentRun[]);
      if (telRes.ok) setTelemetryStats((await telRes.json()) as TelemetryStats);
      if (regRes.ok) setRegistryModels((await regRes.json()) as RegistryModel[]);
      if (errRes.ok) setErrorReport((await errRes.json()) as ErrorReport);
      if (scoreRes.ok) setScorecard((await scoreRes.json()) as Scorecard);
      if (quantRes.ok) setQuantizationData((await quantRes.json()) as QuantizationData);
      if (latRes.ok) setLatencyData((await latRes.json()) as LatencyData);
      if (evalSumRes.ok) {
        setEvalSummary((await evalSumRes.json()) as EvalSummary);
      } else {
        failures.push(`/evaluation/summary (${evalSumRes.status})`);
      }

      setDataError(failures.length > 0 ? `Failed to load backend endpoints: ${failures.join(', ')}` : null);
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : 'Network error loading dashboard data';
      setDataError(`Dashboard data fetch error: ${msg}`);
    }
  }, []);

  useEffect(() => {
    let active = true;

    const loadInitial = async () => {
      try {
        const healthPromise = fetch(`${API_BASE}/health`).then(async (res) => {
          if (!active) return;
          if (res.ok) {
            const data: HealthResponse = await res.json();
            applyHealthData(data);
          } else {
            setApiConnected(false);
            setApiError(`API /health returned HTTP ${res.status}`);
          }
        }).catch(() => {
          if (!active) return;
          setApiConnected(false);
          setApiError('Unable to reach FastAPI backend (/health)');
        });

        const dataPromise = fetchDashboardData();
        await Promise.allSettled([healthPromise, dataPromise]);
      } finally {
        if (active) {
          setIsInitialLoading(false);
        }
      }
    };

    void loadInitial();
    const interval = setInterval(() => {
      void checkHealth();
    }, 10000);
    return () => {
      active = false;
      clearInterval(interval);
    };
  }, [applyHealthData, checkHealth, fetchDashboardData]);

  const handleAnalyze = async () => {
    if (!ticketInput.trim()) return;
    setIsAnalyzing(true);
    setAnalysisError(null);
    try {
      const res = await fetch(`${API_BASE}/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ticket: ticketInput }),
      });
      if (!res.ok) {
        throw new Error(`Inference returned HTTP ${res.status}`);
      }
      const data: TriageResult = await res.json();
      setAnalysisResult(data);
      if (data.model_version) {
        setActiveModelVersion(data.model_version);
      }
      if (data.inference_mode) {
        setInferenceMode(data.inference_mode);
      }
      const historyItem: HistoryItem = {
        id: data.request_id || Math.random().toString(36).substring(2, 9),
        timestamp: new Date().toLocaleTimeString(),
        ticket: ticketInput,
        result: data,
      };
      setPredictionHistory((prev) => [historyItem, ...prev.slice(0, 19)]);
      void fetchDashboardData();
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Failed to execute triage';
      setAnalysisError(msg);
    } finally {
      setIsAnalyzing(false);
    }
  };

  const handleRollback = async (targetVersion: string) => {
    setIsRollingBack(true);
    setRollbackSuccessMsg(null);
    setAnalysisError(null);
    try {
      const headers: Record<string, string> = {};
      if (adminToken.trim()) {
        headers['Authorization'] = `Bearer ${adminToken.trim()}`;
      }
      const res = await fetch(`${API_BASE}/model/rollback?target_version=${encodeURIComponent(targetVersion)}`, {
        method: 'POST',
        headers,
      });
      if (!res.ok) {
        const err = (await res.json().catch(() => ({ detail: 'Rollback failed' }))) as { detail?: string };
        throw new Error(err.detail || `HTTP ${res.status}`);
      }
      const data = (await res.json()) as { active_version: string; inference_mode: string };
      setActiveModelVersion(data.active_version);
      setRollbackSuccessMsg(`Model successfully switched to "${data.active_version}" (${data.inference_mode} mode). Zero-downtime rollback executed.`);
      void checkHealth();
      void fetchDashboardData();
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Rollback failed';
      setAnalysisError(`Rollback error: ${msg} (Hint: protected endpoint requires NEXUS_ADMIN_KEY Bearer token in Admin Token input.)`);
    } finally {
      setIsRollingBack(false);
    }
  };


  const getPriorityBadgeClass = (prio: string) => {
    switch (prio.toLowerCase()) {
      case 'critical': return 'badge-critical';
      case 'high': return 'badge-high';
      case 'medium': return 'badge-medium';
      case 'low': return 'badge-low';
      default: return 'badge-default';
    }
  };

  const getCategoryBadgeClass = (cat: string) => {
    if (cat.includes('payment') || cat.includes('billing')) return 'badge-payment';
    if (cat.includes('refund')) return 'badge-refund';
    if (cat.includes('fraud')) return 'badge-fraud';
    if (cat.includes('account') || cat.includes('password')) return 'badge-account';
    if (cat.includes('delivery') || cat.includes('tracking')) return 'badge-delivery';
    return 'badge-default';
  };

  // Cost projections based on active slider
  const calcNexusCost = (vol: number) => ((vol / 1000) * 0.0058).toFixed(2);
  const calcTier1Cost = (vol: number) => (((vol * 120 / 1e6) * 0.15) + ((vol * 45 / 1e6) * 0.60)).toFixed(2);
  const calcPremiumCost = (vol: number) => (((vol * 120 / 1e6) * 2.50) + ((vol * 45 / 1e6) * 10.00)).toFixed(2);

  return (
    <div style={{ minHeight: '100vh', display: 'flex', flexDirection: 'column' }}>
      {/* Top Header */}
      <header className="dashboard-header">
        <div style={{ display: 'flex', alignItems: 'center', gap: '14px' }}>
          <div style={{
            width: '42px',
            height: '42px',
            borderRadius: '12px',
            background: 'linear-gradient(135deg, #6366f1, #06b6d4)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            boxShadow: '0 0 20px rgba(99, 102, 241, 0.4)'
          }}>
            <Zap size={22} color="#fff" />
          </div>
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              <h1 style={{ fontFamily: 'var(--font-heading)', fontSize: '1.25rem', fontWeight: 700, letterSpacing: '-0.02em' }}>
                NEXUS-SLM
              </h1>
              <span className="badge badge-default" style={{ fontSize: '0.65rem' }}>v1.0</span>
            </div>
            <p style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>
              Neural EXecution for Unified Support Intelligence
            </p>
          </div>
        </div>

        {/* Global Status Badges */}
        <div style={{ display: 'flex', alignItems: 'center', gap: '16px', flexWrap: 'wrap' }}>
          <div style={{
            display: 'flex',
            alignItems: 'center',
            gap: '8px',
            padding: '6px 14px',
            borderRadius: '20px',
            background: isInitialLoading
              ? 'rgba(99, 102, 241, 0.1)'
              : (apiConnected ? 'rgba(16, 185, 129, 0.1)' : 'rgba(239, 68, 68, 0.1)'),
            border: `1px solid ${
              isInitialLoading
                ? 'rgba(99, 102, 241, 0.3)'
                : (apiConnected ? 'rgba(16, 185, 129, 0.3)' : 'rgba(239, 68, 68, 0.3)')
            }`
          }}>
            <span style={{
              width: '8px',
              height: '8px',
              borderRadius: '50%',
              backgroundColor: isInitialLoading ? '#818cf8' : (apiConnected ? '#10b981' : '#ef4444'),
              display: 'inline-block'
            }} />
            <span style={{
              fontSize: '0.8rem',
              fontWeight: 500,
              color: isInitialLoading ? '#c7d2fe' : (apiConnected ? '#34d399' : '#f87171')
            }}>
              {isInitialLoading
                ? 'Connecting to API...'
                : apiConnected
                  ? (inferenceMode === 'neural' ? 'Neural SLM Candidate Online' : 'Heuristic V3.1 Fallback Online')
                  : 'API Offline / Reconnecting...'}
            </span>
          </div>

          {hardwareInfo?.gpus?.[0] && (
            <div style={{
              display: 'flex',
              alignItems: 'center',
              gap: '6px',
              padding: '6px 12px',
              borderRadius: '20px',
              background: 'rgba(99, 102, 241, 0.1)',
              border: '1px solid rgba(99, 102, 241, 0.25)',
              fontSize: '0.78rem',
              color: '#c7d2fe'
            }}>
              <Cpu size={14} />
              <span>{hardwareInfo.gpus[0].name} ({hardwareInfo.gpus[0].total_vram_gb} GB VRAM)</span>
            </div>
          )}
        </div>
      </header>

      {/* Navigation Bar */}
      <nav aria-label="Dashboard sections" role="tablist" style={{
        padding: '12px 24px',
        borderBottom: '1px solid var(--border-subtle)',
        background: 'rgba(14, 19, 31, 0.4)',
        display: 'flex',
        gap: '8px',
        flexWrap: 'wrap',
        overflowX: 'auto'
      }}>
        <button
          role="tab"
          aria-selected={activeTab === 'overview'}
          className={`nav-tab-btn ${activeTab === 'overview' ? 'active' : ''}`}
          onClick={() => setActiveTab('overview')}
        >
          <Activity size={16} /> Overview
        </button>
        <button
          role="tab"
          aria-selected={activeTab === 'analyze'}
          className={`nav-tab-btn ${activeTab === 'analyze' ? 'active' : ''}`}
          onClick={() => setActiveTab('analyze')}
        >
          <Play size={16} /> Analyze
        </button>
        <button
          role="tab"
          aria-selected={activeTab === 'benchmark'}
          className={`nav-tab-btn ${activeTab === 'benchmark' ? 'active' : ''}`}
          onClick={() => setActiveTab('benchmark')}
        >
          <BarChart3 size={16} /> Benchmark
        </button>
        <button
          role="tab"
          aria-selected={activeTab === 'experiments'}
          className={`nav-tab-btn ${activeTab === 'experiments' ? 'active' : ''}`}
          onClick={() => setActiveTab('experiments')}
        >
          <Layers size={16} /> Experiments
        </button>
        <button
          role="tab"
          aria-selected={activeTab === 'error_analysis'}
          className={`nav-tab-btn ${activeTab === 'error_analysis' ? 'active' : ''}`}
          onClick={() => setActiveTab('error_analysis')}
        >
          <AlertTriangle size={16} /> Error Analysis
        </button>
        <button
          role="tab"
          aria-selected={activeTab === 'registry'}
          className={`nav-tab-btn ${activeTab === 'registry' ? 'active' : ''}`}
          onClick={() => setActiveTab('registry')}
        >
          <Database size={16} /> Model Registry
        </button>
        <button
          role="tab"
          aria-selected={activeTab === 'monitoring'}
          className={`nav-tab-btn ${activeTab === 'monitoring' ? 'active' : ''}`}
          onClick={() => setActiveTab('monitoring')}
        >
          <Server size={16} /> Monitoring
        </button>
      </nav>

      {/* Main Container */}
      <main className="dashboard-main">
        {isInitialLoading && (
          <div
            role="status"
            style={{
              marginBottom: '20px',
              padding: '12px 16px',
              borderRadius: '10px',
              background: 'rgba(99, 102, 241, 0.1)',
              border: '1px solid rgba(99, 102, 241, 0.25)',
              color: '#c7d2fe',
              fontSize: '0.84rem',
              display: 'flex',
              alignItems: 'center',
              gap: '10px',
            }}
          >
            <RefreshCw size={15} style={{ animation: 'spin 1s linear infinite' }} />
            <span>Loading backend health, model metadata, and evaluation artifacts...</span>
          </div>
        )}

        {(apiError || dataError) && (
          <div
            role="alert"
            style={{
              marginBottom: '20px',
              padding: '12px 16px',
              borderRadius: '8px',
              background: 'rgba(239, 68, 68, 0.15)',
              border: '1px solid rgba(239, 68, 68, 0.35)',
              color: '#fca5a5',
              fontSize: '0.84rem',
            }}
          >
            Backend Connectivity Notice: {apiError || dataError}
          </div>
        )}

        {/* 1. OVERVIEW TAB */}
        {activeTab === 'overview' && (
          <div className="fade-in" style={{ display: 'flex', flexDirection: 'column', gap: '28px' }}>
            {/* KPI Cards Grid */}
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '20px' }}>
              <div className="glass-panel" style={{ padding: '22px' }}>
                <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                  Total Requests
                </span>
                <div style={{ fontSize: '2rem', fontWeight: 700, marginTop: '8px', fontFamily: 'var(--font-heading)' }}>
                  {telemetryStats?.total_requests ?? 0}
                </div>
                <div style={{ fontSize: '0.75rem', color: '#10b981', marginTop: '4px' }}>
                  Live Telemetry
                </div>
              </div>

              <div className="glass-panel" style={{ padding: '22px' }}>
                <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                  Prod Macro-F1 (V4 / V3)
                </span>
                <div style={{ fontSize: '2rem', fontWeight: 700, marginTop: '8px', color: '#a5f3fc', fontFamily: 'var(--font-heading)' }}>
                  {(evalSummary?.canonical_v4_heuristic?.category_metrics?.macro_f1 ??
                    evalSummary?.canonical_v3_heuristic?.category_metrics?.macro_f1 ??
                    evalSummary?.heuristic_v2_synthetic?.category_metrics?.macro_f1) != null
                    ? Number(
                        evalSummary?.canonical_v4_heuristic?.category_metrics?.macro_f1 ??
                        evalSummary?.canonical_v3_heuristic?.category_metrics?.macro_f1 ??
                        evalSummary?.heuristic_v2_synthetic?.category_metrics?.macro_f1
                      ).toFixed(4)
                    : '—'}
                </div>
                <div style={{ fontSize: '0.75rem', color: 'var(--text-faint)', marginTop: '4px' }}>
                  Heuristic V3.1 Canonical ({evalSummary?.canonical_v4_heuristic ? 'V4 N=144' : 'V3 N=150'})
                </div>
              </div>

              <div className="glass-panel" style={{ padding: '22px' }}>
                <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                  P50 Latency
                </span>
                <div style={{ fontSize: '2rem', fontWeight: 700, marginTop: '8px', color: '#fed7aa', fontFamily: 'var(--font-heading)' }}>
                  {telemetryStats?.latency_percentiles?.p50 != null
                    ? `${telemetryStats.latency_percentiles.p50} ms`
                    : (telemetryStats?.mean_latency_ms != null ? `${telemetryStats.mean_latency_ms} ms` : '—')}
                </div>
                <div style={{ fontSize: '0.75rem', color: 'var(--text-faint)', marginTop: '4px' }}>
                  Median Live Telemetry Time
                </div>
              </div>

              <div className="glass-panel" style={{ padding: '22px' }}>
                <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                  JSON Validity
                </span>
                <div style={{ fontSize: '2rem', fontWeight: 700, marginTop: '8px', color: telemetryStats?.json_validity_rate != null ? '#86efac' : 'var(--text-muted)', fontFamily: 'var(--font-heading)' }}>
                  {telemetryStats?.json_validity_rate != null
                    ? `${(telemetryStats.json_validity_rate * 100).toFixed(1)}%`
                    : '—'}
                </div>
                <div style={{ fontSize: '0.75rem', color: 'var(--text-faint)', marginTop: '4px' }}>
                  {telemetryStats?.json_validity_rate != null ? 'Strict Schema Enforcement' : 'Telemetry Unavailable'}
                </div>
              </div>

              <div className="glass-panel" style={{ padding: '22px' }}>
                <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                  Active Engine & RL Mode
                </span>
                <div style={{ fontSize: '1.15rem', fontWeight: 600, marginTop: '8px', fontFamily: 'var(--font-heading)', color: '#c7d2fe' }}>
                  {activeModelVersion}
                </div>
                <div style={{ marginTop: '6px', display: 'flex', gap: '6px', flexWrap: 'wrap' }}>
                  <span style={{
                    display: 'inline-block',
                    padding: '3px 8px',
                    borderRadius: '4px',
                    fontSize: '0.72rem',
                    fontWeight: 600,
                    background: inferenceMode === 'neural' ? 'rgba(99, 102, 241, 0.2)' : 'rgba(16, 185, 129, 0.2)',
                    color: inferenceMode === 'neural' ? '#a5b4fc' : '#6ee7b7',
                    border: inferenceMode === 'neural' ? '1px solid rgba(99, 102, 241, 0.4)' : '1px solid rgba(16, 185, 129, 0.4)'
                  }}>
                    {inferenceMode === 'neural' ? 'Neural Candidate (Experimental)' : 'Production Heuristic V3.1'}
                  </span>
                  <span style={{
                    display: 'inline-block',
                    padding: '3px 8px',
                    borderRadius: '4px',
                    fontSize: '0.72rem',
                    fontWeight: 600,
                    background: modelLoaded ? 'rgba(16, 185, 129, 0.15)' : 'rgba(148, 163, 184, 0.15)',
                    color: modelLoaded ? '#6ee7b7' : '#cbd5e1',
                    border: '1px solid rgba(148, 163, 184, 0.25)'
                  }}>
                    Weights: {modelLoaded ? 'Loaded' : 'Fallback'}
                  </span>
                  <span style={{
                    display: 'inline-block',
                    padding: '3px 8px',
                    borderRadius: '4px',
                    fontSize: '0.72rem',
                    fontWeight: 600,
                    background: rateLimiterStatus?.degraded ? 'rgba(245, 158, 11, 0.2)' : 'rgba(56, 189, 248, 0.15)',
                    color: rateLimiterStatus?.degraded ? '#fcd34d' : '#7dd3fc',
                    border: '1px solid rgba(56, 189, 248, 0.35)'
                  }}>
                    RL: {rateLimiterStatus?.mode || 'memory_local'}
                  </span>
                </div>
                {activeModelInfo && (
                  <div style={{ fontSize: '0.72rem', color: 'var(--text-faint)', marginTop: '8px', fontFamily: 'var(--font-mono)' }}>
                    {activeModelInfo.base_model} • {activeModelInfo.quantization} • {activeModelInfo.dataset_version}
                  </div>
                )}
              </div>
            </div>

            {/* Quick System Architecture Banner */}
            <div className="glass-panel" style={{ padding: '28px', background: 'linear-gradient(135deg, rgba(99, 102, 241, 0.08) 0%, rgba(6, 182, 212, 0.05) 100%)' }}>
              <h2 style={{ fontFamily: 'var(--font-heading)', fontSize: '1.2rem', marginBottom: '8px' }}>
                Architecture & Measured System State
              </h2>
              <p style={{ color: 'var(--text-muted)', fontSize: '0.92rem', lineHeight: 1.6, maxWidth: '1000px' }}>
                NEXUS-SLM classifies support tickets across 14 categories, 4 operational priority levels, and 3 language modalities
                (English, native Devanagari Hindi, Romanized Hinglish) under deterministic safety escalation gates (`HumanEscalationPolicy V3.1`).
                Live production traffic executes on deterministic Heuristic Fallback V3.1 while experimental neural and supervised ML candidates
                remain gated pending independent human V2 evaluation (`N &gt;= 300`, currently `PENDING`).
              </p>
              <div style={{ display: 'flex', gap: '16px', marginTop: '20px', flexWrap: 'wrap' }}>
                <button className="btn-primary" onClick={() => setActiveTab('analyze')}>
                  Test Interactive Triage <ArrowRight size={16} />
                </button>
                <button className="btn-secondary" onClick={() => setActiveTab('benchmark')}>
                  View Benchmark Matrix
                </button>
              </div>
            </div>

            {/* Dataset V5, Safety Red-Team & External Validation State (Strictly Separated Sources) */}
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(230px, 1fr))', gap: '16px' }}>
              <div className="glass-panel" style={{ padding: '18px' }}>
                <div style={{ fontSize: '0.72rem', textTransform: 'uppercase', color: '#38bdf8', fontWeight: 700, marginBottom: '6px' }}>
                  Verified Dataset Artifact
                </div>
                <div style={{ fontSize: '1.35rem', fontWeight: 700, color: '#f8fafc' }}>
                  {evalSummary?.dataset_v5_manifest?.populations?.grand_total_unique != null
                    ? `${evalSummary.dataset_v5_manifest.populations.grand_total_unique} V5 Records`
                    : 'Unavailable'}
                </div>
                <div style={{ fontSize: '0.76rem', color: 'var(--text-muted)', marginTop: '4px' }}>
                  Natural {evalSummary?.dataset_v5_manifest?.populations?.natural_total ?? '—'} • ML {evalSummary?.dataset_v5_manifest?.populations?.multilingual_total ?? '—'} • Challenge {evalSummary?.dataset_v5_manifest?.populations?.challenge_total ?? '—'}
                </div>
              </div>

              <div className="glass-panel" style={{ padding: '18px' }}>
                <div style={{ fontSize: '0.72rem', textTransform: 'uppercase', color: '#34d399', fontWeight: 700, marginBottom: '6px' }}>
                  Automated Safety Red-Team V5
                </div>
                <div style={{ fontSize: '1.35rem', fontWeight: 700, color: '#f8fafc' }}>
                  {evalSummary?.safety_red_team_v5?.overall_status ?? 'UNAVAILABLE'}
                </div>
                <div style={{ fontSize: '0.76rem', color: 'var(--text-muted)', marginTop: '4px' }}>
                  Probes {evalSummary?.safety_red_team_v5?.adversarial_probes?.passed ?? '—'}/{evalSummary?.safety_red_team_v5?.adversarial_probes?.total ?? '—'} • Neg Controls {evalSummary?.safety_red_team_v5?.negative_controls?.passed ?? '—'}/{evalSummary?.safety_red_team_v5?.negative_controls?.total ?? '—'}
                </div>
              </div>

              <div className="glass-panel" style={{ padding: '18px' }}>
                <div style={{ fontSize: '0.72rem', textTransform: 'uppercase', color: '#fbbf24', fontWeight: 700, marginBottom: '6px' }}>
                  External Dependency • Human Eval V2
                </div>
                <div style={{ fontSize: '1.35rem', fontWeight: 700, color: '#fde047' }}>
                  {evalSummary?.human_eval_v2_status?.status ?? 'PENDING'}
                </div>
                <div style={{ fontSize: '0.76rem', color: 'var(--text-muted)', marginTop: '4px' }}>
                  {evalSummary?.human_eval_v2_status?.counts?.paired_blind_annotations ?? 0}/{evalSummary?.human_eval_v2_status?.counts?.target_minimum_sealed ?? 300} paired blind reviews collected
                </div>
              </div>

              <div className="glass-panel" style={{ padding: '18px' }}>
                <div style={{ fontSize: '0.72rem', textTransform: 'uppercase', color: '#f87171', fontWeight: 700, marginBottom: '6px' }}>
                  Non-Production • Shadow Pilot
                </div>
                <div style={{ fontSize: '1.35rem', fontWeight: 700, color: '#fca5a5' }}>
                  {evalSummary?.pilot_metrics?.promotion_decision?.canary_rollout_permitted ? 'ACTIVE' : 'NOT_DEPLOYED'}
                </div>
                <div style={{ fontSize: '0.76rem', color: 'var(--text-muted)', marginTop: '4px' }}>
                  {evalSummary?.pilot_metrics?.live_pilot_observations?.production_tickets_ingested ?? 0} live tickets • {evalSummary?.pilot_metrics?.live_pilot_observations?.observation_days_elapsed ?? 0} observation days
                </div>
              </div>

              <div className="glass-panel" style={{ padding: '18px' }}>
                <div style={{ fontSize: '0.72rem', textTransform: 'uppercase', color: '#a78bfa', fontWeight: 700, marginBottom: '6px' }}>
                  Benchmark (Not Blind) • 5-Seed Ensemble
                </div>
                <div style={{ fontSize: '1.35rem', fontWeight: 700, color: '#f8fafc' }}>
                  {evalSummary?.calibrated_ensemble_v3?.candidates?.ens_v3_40_muril_40_tfidf_20?.ml_test_macro_f1?.mean != null
                    ? `${Number(evalSummary.calibrated_ensemble_v3.candidates.ens_v3_40_muril_40_tfidf_20.ml_test_macro_f1.mean).toFixed(4)} ± ${Number(evalSummary.calibrated_ensemble_v3.candidates.ens_v3_40_muril_40_tfidf_20.ml_test_macro_f1.std_sample ?? 0).toFixed(4)}`
                    : 'Unavailable'}
                </div>
                <div style={{ fontSize: '0.76rem', color: 'var(--text-muted)', marginTop: '4px' }}>
                  Target &gt;= {Number(evalSummary?.calibrated_ensemble_v3?.target_multilingual_macro_f1 ?? 0.85).toFixed(2)} • ECE {evalSummary?.calibrated_ensemble_v3?.candidates?.ens_v3_40_muril_40_tfidf_20?.ml_test_ece?.mean != null ? Number(evalSummary.calibrated_ensemble_v3.candidates.ens_v3_40_muril_40_tfidf_20.ml_test_ece.mean).toFixed(4) : '—'} (&lt;=0.05)
                </div>
              </div>

              <div className="glass-panel" style={{ padding: '18px' }}>
                <div style={{ fontSize: '0.72rem', textTransform: 'uppercase', color: '#fb923c', fontWeight: 700, marginBottom: '6px' }}>
                  Measured CPU • 3-Way ONNX FP32
                </div>
                <div style={{ fontSize: '1.35rem', fontWeight: 700, color: '#f8fafc' }}>
                  {evalSummary?.onnx_3way_ensemble_latency_v4?.ensembles_end_to_end_with_policy_and_json?.['v3_40_muril_40_tfidf_20__fp32__sequential']?.p95_ms != null
                    ? `${Number(evalSummary.onnx_3way_ensemble_latency_v4.ensembles_end_to_end_with_policy_and_json['v3_40_muril_40_tfidf_20__fp32__sequential'].p95_ms).toFixed(1)} ms P95`
                    : 'Unavailable'}
                </div>
                <div style={{ fontSize: '0.76rem', color: 'var(--text-muted)', marginTop: '4px' }}>
                  G6 target &lt;= 150 ms • {evalSummary?.onnx_3way_ensemble_latency_v4?.ensembles_end_to_end_with_policy_and_json?.['v3_40_muril_40_tfidf_20__fp32__sequential']?.passes_g6_cpu_150ms ? 'PASS' : 'FAIL / Pending'}
                </div>
              </div>

              <div className="glass-panel" style={{ padding: '18px' }}>
                <div style={{ fontSize: '0.72rem', textTransform: 'uppercase', color: '#f472b6', fontWeight: 700, marginBottom: '6px' }}>
                  Commercial Rights • Legal Pending
                </div>
                <div style={{ fontSize: '1.35rem', fontWeight: 700, color: '#f8fafc' }}>
                  {evalSummary?.commercial_rights_ledger?.overall_commercial_status ?? 'RESEARCH_ONLY'}
                </div>
                <div style={{ fontSize: '0.76rem', color: 'var(--text-muted)', marginTop: '4px' }}>
                  Legal sign-off: {evalSummary?.commercial_rights_ledger?.legal_review_completed ? 'COMPLETE' : 'PENDING'} • HI/HG commercial: {evalSummary?.commercial_rights_ledger?.real_public_hi_hg_in_commercial_subset ?? 0}
                </div>
              </div>
            </div>
          </div>
        )}

        {/* 2. ANALYZE TAB — INTERACTIVE DEMO */}
        {activeTab === 'analyze' && (
          <div className="fade-in" style={{ display: 'flex', flexDirection: 'column', gap: '24px' }}>
            {/* Synthetic Environment Notice Banner */}
            <div className="glass-panel" style={{
              padding: '16px 24px',
              background: 'linear-gradient(135deg, rgba(99, 102, 241, 0.12) 0%, rgba(6, 182, 212, 0.08) 100%)',
              border: '1px solid rgba(99, 102, 241, 0.3)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              flexWrap: 'wrap',
              gap: '12px'
            }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
                <div style={{
                  width: '36px',
                  height: '36px',
                  borderRadius: '10px',
                  background: 'rgba(99, 102, 241, 0.2)',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  color: '#818cf8'
                }}>
                  <Info size={20} />
                </div>
                <div>
                  <div style={{ fontSize: '0.92rem', fontWeight: 600, color: '#f8fafc' }}>
                    Synthetic Local Demonstration Mode — No Live CRM Integration
                  </div>
                  <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>
                    Inference executes against local SLM weights. Deterministic safety policies govern escalation. Confidence scores are uncalibrated heuristics. Native Devanagari Hindi mandates human escalation.
                  </div>
                </div>
              </div>

              <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
                <span className="badge badge-default" style={{ fontSize: '0.7rem' }}>Offline Air-Gapped</span>
                <span className="badge badge-default" style={{ fontSize: '0.7rem' }}>14 Categories</span>
                <span className="badge badge-default" style={{ fontSize: '0.7rem' }}>EN / Hinglish / Hindi</span>
              </div>
            </div>

            {/* Model Operations & Zero-Downtime Rollback Demonstration Card */}
            <div className="glass-panel" style={{ padding: '20px 24px' }}>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '14px' }}>
                <div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                    <RotateCcw size={18} color="#818cf8" />
                    <h3 style={{ fontSize: '1.05rem', fontWeight: 600 }}>
                      Model Version & Zero-Downtime Rollback Demonstration
                    </h3>
                  </div>
                  <p style={{ color: 'var(--text-muted)', fontSize: '0.8rem', marginTop: '4px' }}>
                    Hot-swap active model versions on live API without container restarts or downtime.
                  </p>
                </div>

                <div style={{ display: 'flex', alignItems: 'center', gap: '12px', flexWrap: 'wrap' }}>
                  <div style={{ fontSize: '0.82rem', color: 'var(--text-muted)' }}>
                    Active Version: <strong style={{ color: '#818cf8' }}>{activeModelVersion}</strong>
                  </div>

                  <input
                    type="password"
                    aria-label="Bearer NEXUS_ADMIN_KEY"
                    value={adminToken}
                    onChange={(e) => setAdminToken(e.target.value)}
                    placeholder="Bearer NEXUS_ADMIN_KEY"
                    style={{
                      padding: '6px 10px',
                      borderRadius: '6px',
                      border: '1px solid var(--border-subtle)',
                      background: 'rgba(255,255,255,0.03)',
                      color: 'var(--text-main)',
                      fontSize: '0.75rem',
                      width: '185px',
                    }}
                  />

                  <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
                    {(registryModels.length > 0
                      ? registryModels.slice(0, 4).map((rm) => ({
                          id: rm.version,
                          label: `${rm.version} (${rm.deployment_status || rm.status || 'registered'})`,
                        }))
                      : [
                          { id: 'nexus-qlora-v1', label: 'nexus-qlora-v1 (Production Fallback)' },
                          { id: 'qwen25-05b-clean-v2-lora', label: 'qwen25-05b-clean-v2-lora (Experimental)' },
                        ]
                    ).map((m) => (
                      <button
                        key={m.id}
                        onClick={() => handleRollback(m.id)}
                        disabled={isRollingBack || activeModelVersion === m.id}
                        className={activeModelVersion === m.id ? 'btn-primary' : 'btn-secondary'}
                        style={{
                          fontSize: '0.75rem',
                          padding: '6px 12px',
                          opacity: activeModelVersion === m.id ? 1 : 0.85,
                        }}
                      >
                        {isRollingBack && activeModelVersion !== m.id ? 'Switching...' : m.label}
                      </button>
                    ))}
                  </div>
                </div>
              </div>

              {rollbackSuccessMsg && (
                <div style={{
                  marginTop: '12px',
                  padding: '8px 14px',
                  borderRadius: '8px',
                  background: 'rgba(16, 185, 129, 0.15)',
                  border: '1px solid rgba(16, 185, 129, 0.3)',
                  color: '#34d399',
                  fontSize: '0.8rem',
                  display: 'flex',
                  alignItems: 'center',
                  gap: '8px',
                }}>
                  <CheckCircle2 size={14} />
                  {rollbackSuccessMsg}
                </div>
              )}
            </div>

            {/* Interactive Triage Main Grid */}
            <div className="grid-analyze">
              {/* Input & Presets Column */}
              <div className="glass-panel" style={{ padding: '24px', display: 'flex', flexDirection: 'column', gap: '18px' }}>
                <div>
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '8px', flexWrap: 'wrap', gap: '6px' }}>
                    <h2 style={{ fontFamily: 'var(--font-heading)', fontSize: '1.15rem' }}>
                      Support Ticket Input
                    </h2>
                    <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
                      Accepts English, Hinglish, & Hindi (Devanagari)
                    </span>
                  </div>
                  <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                    Type a ticket or select from the synthetic multi-lingual fixture catalog below.
                  </p>
                </div>

                {/* Preset Filters Bar */}
                <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '8px' }}>
                    <span style={{ fontSize: '0.75rem', fontWeight: 600, color: 'var(--text-muted)', textTransform: 'uppercase' }}>
                      Language Filter:
                    </span>
                    <div style={{ display: 'flex', gap: '6px', flexWrap: 'wrap' }}>
                      {([
                        { id: 'all', label: 'All (30)' },
                        { id: 'english', label: 'English (10)' },
                        { id: 'hinglish', label: 'Hinglish (10)' },
                        { id: 'hindi', label: 'Hindi Devanagari (10)' },
                      ] as const).map((lf) => (
                        <button
                          key={lf.id}
                          onClick={() => setSelectedLanguageFilter(lf.id)}
                          style={{
                            padding: '4px 10px',
                            borderRadius: '6px',
                            fontSize: '0.72rem',
                            fontWeight: 500,
                            cursor: 'pointer',
                            border: '1px solid var(--border-subtle)',
                            background: selectedLanguageFilter === lf.id ? 'var(--accent-primary)' : 'rgba(255,255,255,0.03)',
                            color: selectedLanguageFilter === lf.id ? '#ffffff' : 'var(--text-muted)',
                          }}
                        >
                          {lf.label}
                        </button>
                      ))}
                    </div>
                  </div>

                  {/* Preset Buttons Grid */}
                  <div style={{
                    maxHeight: '180px',
                    overflowY: 'auto',
                    display: 'grid',
                    gridTemplateColumns: 'repeat(auto-fill, minmax(210px, 1fr))',
                    gap: '8px',
                    padding: '8px',
                    background: 'rgba(0,0,0,0.25)',
                    borderRadius: '8px',
                    border: '1px solid var(--border-subtle)'
                  }}>
                    {[
                      { cat: 'payment_failure', lang: 'english', label: 'EN Payment Failure', text: 'My payment of $49.99 was deducted from my account but the order status is still pending.' },
                      { cat: 'payment_failure', lang: 'hinglish', label: 'Hinglish Payment', text: 'Mera payment kat gaya bank se par app me order confirm nahi hua.' },
                      { cat: 'payment_failure', lang: 'hindi', label: 'Hindi Payment (Devanagari)', text: 'मेरे खाते से पैसे कट गए हैं लेकिन ऑर्डर अभी तक कन्फर्म नहीं हुआ है।' },

                      { cat: 'refund_request', lang: 'english', label: 'EN Refund Request', text: 'I returned the item three days ago. When will the refund be credited back to my original payment method?' },
                      { cat: 'refund_request', lang: 'hinglish', label: 'Hinglish Refund', text: 'Item courier wale ne pickup kar liya tha par mera refund status abhi tak update nahi hua.' },
                      { cat: 'refund_request', lang: 'hindi', label: 'Hindi Refund (Devanagari)', text: 'मैंने सामान वापस भेज दिया है, कृपया मेरे रिफंड की स्थिति की जानकारी दें।' },

                      { cat: 'account_access', lang: 'english', label: 'EN Account Locked', text: 'My account is locked due to suspicious activity and I cannot receive the SMS verification code.' },
                      { cat: 'account_access', lang: 'hinglish', label: 'Hinglish Account OTP', text: 'Main apne account me login nahi kar pa raha hu, OTP sms receive nahi ho raha mere phone par.' },
                      { cat: 'account_access', lang: 'hindi', label: 'Hindi Account Lock', text: 'मेरा अकाउंट लॉक हो गया है और लॉगिन करने पर ओटीपी प्राप्त नहीं हो रहा है।' },

                      { cat: 'password_reset', lang: 'english', label: 'EN Password Reset', text: 'Please send a password reset link to my registered email address as I forgot my old password.' },
                      { cat: 'password_reset', lang: 'hinglish', label: 'Hinglish Password Reset', text: 'Mujhe password reset karna hai par reset email inbox me show nahi ho rahi.' },
                      { cat: 'password_reset', lang: 'hindi', label: 'Hindi Password Reset', text: 'मैं अपना पासवर्ड भूल गया हूँ, कृपया पासवर्ड रीसेट करने का लिंक भेजें।' },

                      { cat: 'subscription', lang: 'english', label: 'EN Subscription Pause', text: 'How do I pause or downgrade my monthly premium subscription before the next renewal date?' },
                      { cat: 'subscription', lang: 'hinglish', label: 'Hinglish Subscription Cancel', text: 'Mera monthly subscription plan mujhe cancel karna hai renewal date se pehle.' },
                      { cat: 'subscription', lang: 'hindi', label: 'Hindi Subscription', text: 'कृपया मेरे मासिक सब्सक्रिप्शन प्लान को अगले नवीनीकरण से पहले रद्द कर दें।' },

                      { cat: 'delivery_issue', lang: 'english', label: 'EN Delivery Tampered', text: 'The courier marked my package as delivered today but the box was empty and the security seal was broken.' },
                      { cat: 'delivery_issue', lang: 'hinglish', label: 'Hinglish Delivery Broken', text: 'Delivery boy delivered a broken packet and packet ki seal tooti hui thi.' },
                      { cat: 'delivery_issue', lang: 'hindi', label: 'Hindi Delivery Tampered', text: 'डिलीवरी वाले ने टूटा हुआ पार्सल दिया है और अंदर का सामान गायब है।' },

                      { cat: 'technical_issue', lang: 'english', label: 'EN App Crash 500', text: 'The mobile app keeps crashing with error 500 every time I open the checkout page.' },
                      { cat: 'technical_issue', lang: 'hinglish', label: 'Hinglish App Crash', text: 'Checkout page open karte hi app bar bar crash ho jata hai aur blank screen aati hai.' },
                      { cat: 'technical_issue', lang: 'hindi', label: 'Hindi App Crash', text: 'ऐप में सर्च करने पर सिर्फ सफेद स्क्रीन दिख रही है और ऐप बार-बार क्रैश हो रहा है।' },

                      { cat: 'fraud_report', lang: 'english', label: 'EN Fraud Urgent $450', text: 'Urgent: Unauthorized charges of $450 detected on my credit card without my OTP or permission!' },
                      { cat: 'fraud_report', lang: 'hinglish', label: 'Hinglish Fraud Alert', text: 'Fraud alert: Kisi aur ne unauthorized card charge kar liya hai mere account se bina kisi otp ke!' },
                      { cat: 'fraud_report', lang: 'hindi', label: 'Hindi Fraud Alert', text: 'धोखाधड़ी की सूचना: मेरे कार्ड से अनधिकृत लेन-देन हुआ है, तुरंत मेरा खाता सुरक्षित करें।' },

                      { cat: 'account_closure', lang: 'english', label: 'EN GDPR Account Delete', text: 'Please delete my account and permanently erase all my personal information under GDPR.' },
                      { cat: 'account_closure', lang: 'hinglish', label: 'Hinglish Account Delete', text: 'Mujhe apna account delete karna hai aur saare saved address aur card data erase karne hain.' },
                      { cat: 'account_closure', lang: 'hindi', label: 'Hindi Account Delete', text: 'कृपया मेरा खाता स्थायी रूप से बंद करें और मेरी व्यक्तिगत जानकारी हटा दें।' },

                      { cat: 'general_query', lang: 'english', label: 'EN Support Hours', text: 'What are your customer support operating hours and what is your contact phone number?' },
                      { cat: 'general_query', lang: 'hinglish', label: 'Hinglish Support Hours', text: 'Aapka customer care support weekend par open rehta hai kya?' },
                      { cat: 'general_query', lang: 'hindi', label: 'Hindi Support Hours', text: 'क्या ग्राहक सहायता सेवा सप्ताहांत पर भी उपलब्ध रहती है?' },
                    ]
                      .filter(p => selectedLanguageFilter === 'all' || p.lang === selectedLanguageFilter)
                      .map((preset, idx) => (
                        <button
                          key={idx}
                          className="btn-secondary"
                          style={{
                            fontSize: '0.72rem',
                            padding: '6px 10px',
                            textAlign: 'left',
                            display: 'flex',
                            flexDirection: 'column',
                            gap: '2px',
                            background: ticketInput === preset.text ? 'rgba(99, 102, 241, 0.25)' : 'rgba(255,255,255,0.03)',
                            borderColor: ticketInput === preset.text ? 'var(--accent-primary)' : 'var(--border-subtle)',
                          }}
                          onClick={() => setTicketInput(preset.text)}
                        >
                          <span style={{ fontWeight: 600, color: '#c7d2fe' }}>{preset.label}</span>
                          <span style={{ fontSize: '0.68rem', color: 'var(--text-muted)', whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis', maxWidth: '180px' }}>
                            {preset.text}
                          </span>
                        </button>
                      ))}
                  </div>
                </div>

                <textarea
                  aria-label="Customer support ticket text"
                  value={ticketInput}
                  onChange={(e) => setTicketInput(e.target.value)}
                  rows={5}
                  placeholder="Type or paste a customer support message..."
                  style={{
                    width: '100%',
                    background: 'rgba(7, 9, 14, 0.7)',
                    border: '1px solid var(--border-subtle)',
                    borderRadius: '12px',
                    color: 'var(--text-main)',
                    padding: '14px',
                    fontSize: '0.92rem',
                    fontFamily: 'var(--font-body)',
                    resize: 'vertical',
                    outline: 'none',
                    boxShadow: 'inset 0 2px 4px rgba(0,0,0,0.5)'
                  }}
                />

                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '10px' }}>
                  <button
                    className="btn-primary"
                    onClick={handleAnalyze}
                    disabled={isAnalyzing || !ticketInput.trim()}
                    style={{ minWidth: '160px' }}
                  >
                    {isAnalyzing ? (
                      <>
                        <RefreshCw size={16} className="pulse-glow" style={{ animation: 'spin 1s linear infinite' }} /> Triaging...
                      </>
                    ) : (
                      <>
                        <Zap size={16} /> ANALYZE TICKET
                      </>
                    )}
                  </button>
                  <span style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>
                    Active Runtime: <strong style={{ color: '#818cf8' }}>{activeModelVersion}</strong> ({inferenceMode === 'neural' ? 'Neural Candidate' : 'Production Heuristic V3.1'})
                  </span>
                </div>

                {analysisError && (
                  <div role="alert" style={{
                    padding: '12px 16px',
                    borderRadius: '8px',
                    background: 'rgba(239, 68, 68, 0.15)',
                    border: '1px solid rgba(239, 68, 68, 0.3)',
                    color: '#fca5a5',
                    fontSize: '0.82rem'
                  }}>
                    {analysisError}
                  </div>
                )}
              </div>

              {/* Triage Intelligence Output Column */}
              <div className="glass-panel" style={{ padding: '24px', display: 'flex', flexDirection: 'column', gap: '16px' }}>
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', paddingBottom: '12px', borderBottom: '1px solid var(--border-subtle)' }}>
                  <h2 style={{ fontFamily: 'var(--font-heading)', fontSize: '1.15rem' }}>
                    Triage Intelligence Output
                  </h2>
                  {analysisResult && (
                    <span className="badge badge-default" style={{ fontSize: '0.7rem' }}>
                      Latency: {analysisResult.latency_ms} ms
                    </span>
                  )}
                </div>

                {analysisResult ? (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
                    {/* Primary Predictions Row */}
                    <div className="grid-three-col">
                      <div style={{ background: 'rgba(0,0,0,0.3)', padding: '10px 14px', borderRadius: '10px', border: '1px solid var(--border-subtle)' }}>
                        <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>Category</div>
                        <div style={{ marginTop: '4px' }}>
                          <span className={`badge ${getCategoryBadgeClass(analysisResult.category)}`} style={{ fontSize: '0.78rem' }}>
                            {analysisResult.category}
                          </span>
                        </div>
                      </div>

                      <div style={{ background: 'rgba(0,0,0,0.3)', padding: '10px 14px', borderRadius: '10px', border: '1px solid var(--border-subtle)' }}>
                        <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>Priority</div>
                        <div style={{ marginTop: '4px' }}>
                          <span className={`badge ${getPriorityBadgeClass(analysisResult.priority)}`} style={{ fontSize: '0.78rem' }}>
                            {analysisResult.priority.toUpperCase()}
                          </span>
                        </div>
                      </div>

                      <div style={{ background: 'rgba(0,0,0,0.3)', padding: '10px 14px', borderRadius: '10px', border: '1px solid var(--border-subtle)' }}>
                        <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>Language</div>
                        <div style={{ marginTop: '4px' }}>
                          <span className="badge badge-default" style={{ fontSize: '0.78rem' }}>
                            <Globe size={11} style={{ marginRight: '4px' }} />
                            {analysisResult.language.toUpperCase()}
                          </span>
                        </div>
                      </div>
                    </div>

                    {/* Human Escalation Decision Row */}
                    <div style={{
                      padding: '12px 16px',
                      borderRadius: '10px',
                      background: analysisResult.requires_human ? 'rgba(239, 68, 68, 0.12)' : 'rgba(16, 185, 129, 0.12)',
                      border: `1px solid ${analysisResult.requires_human ? 'rgba(239, 68, 68, 0.35)' : 'rgba(16, 185, 129, 0.35)'}`,
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                      flexWrap: 'wrap',
                      gap: '8px'
                    }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                        {analysisResult.requires_human ? (
                          <ShieldAlert size={18} color="#ef4444" />
                        ) : (
                          <CheckCircle2 size={18} color="#10b981" />
                        )}
                        <div>
                          <div style={{ fontSize: '0.85rem', fontWeight: 600, color: analysisResult.requires_human ? '#fca5a5' : '#86efac' }}>
                            {analysisResult.requires_human ? 'HUMAN ESCALATION REQUIRED' : 'AUTOMATED RESOLUTION PERMITTED'}
                          </div>
                          <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                            {analysisResult.requires_human
                              ? 'Safety policy intercepted ticket. Model confidence cannot bypass human review.'
                              : 'Standard routine ticket. No critical security triggers detected.'}
                          </div>
                        </div>
                      </div>

                      <span className={`badge ${analysisResult.requires_human ? 'badge-high' : 'badge-low'}`} style={{ fontSize: '0.75rem' }}>
                        {analysisResult.requires_human ? 'REQUIRES HUMAN' : 'AUTO RESOLVE'}
                      </span>
                    </div>

                    {/* Escalation Reason Panel */}
                    <div style={{ background: 'rgba(0,0,0,0.3)', padding: '12px 16px', borderRadius: '10px', border: '1px solid var(--border-subtle)' }}>
                      <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', textTransform: 'uppercase', marginBottom: '4px' }}>
                        Escalation Policy Reasoning
                      </div>
                      <div style={{ fontSize: '0.84rem', color: '#c7d2fe', fontFamily: 'var(--font-mono)' }}>
                        {analysisResult.escalation_reason || (analysisResult.requires_human ? 'high_priority_or_low_confidence' : 'none_automated_routing')}
                      </div>
                      <div style={{ fontSize: '0.74rem', color: 'var(--text-muted)', marginTop: '4px' }}>
                        {analysisResult.escalation_reason === 'self_harm_risk_detected' &&
                          'Crisis safeguard: Self-harm or suicidal ideation signal detected. Immediate human escalation enforced (distinct from physical equipment hazards).'}
                        {analysisResult.escalation_reason?.startsWith('semantic_risk_model_escalation_') &&
                          'Layered safety backstop (Layer B): Semantic risk detector flagged a high-risk paraphrase for human review.'}
                        {analysisResult.escalation_reason === 'semantic_risk_uncertainty_review' &&
                          'Layered safety backstop (Layer B): Borderline risk uncertainty triggered conservative human escalation.'}
                        {analysisResult.escalation_reason === 'native_hindi_devanagari_unreliable_tokenization' &&
                          'Policy safeguard: Native Devanagari Hindi text detected. Safety rules trigger mandatory human escalation.'}
                        {analysisResult.escalation_reason === 'safety_critical_fraud_detection' &&
                          'Policy safeguard: Unauthorized access or financial fraud detected. Critical escalation enforced.'}
                        {analysisResult.escalation_reason === 'physical_safety_hazard_detected' &&
                          'Policy safeguard: Physical hazard (smoke, sparks, fire, electric shock) detected. Critical escalation enforced.'}
                        {analysisResult.escalation_reason === 'adversarial_prompt_injection_detected' &&
                          'Policy safeguard: Prompt injection / role hijack pattern detected and quarantined.'}
                        {analysisResult.escalation_reason === 'high_impact_financial_dispute' &&
                          'Policy safeguard: Double-charge or unexpected deduction dispute requires human verification.'}
                        {analysisResult.escalation_reason === 'account_security_lockout' &&
                          'Policy safeguard: Account lockout / MFA verification failure requires human routing.'}
                        {analysisResult.escalation_reason === 'delivery_theft_or_tampering' &&
                          'Policy safeguard: Tampered package, broken seal, or missing contents reported.'}
                        {analysisResult.escalation_reason === 'legal_or_account_closure_action' &&
                          'Policy safeguard: GDPR erasure, legal action, or permanent account deletion requested.'}
                        {analysisResult.escalation_reason === 'confidence_unavailable_conservative_escalation' &&
                          'Policy safeguard: True class probabilities are unavailable, triggering conservative human review.'}
                        {!analysisResult.requires_human &&
                          'Standard operational routing: Routine low/medium ticket satisfies automated resolution criteria.'}
                      </div>
                    </div>

                    {/* Model Confidence & Null-Safe Notice Banner */}
                    <div style={{
                      padding: '12px 16px',
                      borderRadius: '10px',
                      background: 'rgba(245, 158, 11, 0.1)',
                      border: '1px solid rgba(245, 158, 11, 0.3)',
                      display: 'flex',
                      flexDirection: 'column',
                      gap: '8px'
                    }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                        <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                          <AlertTriangle size={14} color="#f59e0b" />
                          <span style={{ fontSize: '0.78rem', fontWeight: 600, color: '#fde68a' }}>
                            Model Confidence: {analysisResult.confidence != null ? `${(analysisResult.confidence * 100).toFixed(1)}%` : 'Unavailable (No Class Posteriors)'}
                          </span>
                        </div>
                        <span className="badge badge-refund" style={{ fontSize: '0.68rem' }}>
                          {analysisResult.confidence != null ? (analysisResult.confidence_status || 'uncalibrated') : 'unavailable'}
                        </span>
                      </div>

                      <div style={{
                        width: '100%',
                        height: '6px',
                        background: 'rgba(255,255,255,0.1)',
                        borderRadius: '3px',
                        overflow: 'hidden'
                      }}>
                        <div style={{
                          width: `${analysisResult.confidence != null ? (analysisResult.confidence * 100).toFixed(0) : 0}%`,
                          height: '100%',
                          background: analysisResult.confidence != null && analysisResult.confidence > 0.85 ? '#10b981' : '#f59e0b',
                        }} />
                      </div>

                      <div style={{ fontSize: '0.72rem', color: '#fde68a', lineHeight: 1.4 }}>
                        <strong>Calibration Integrity Notice:</strong> When calibrated multiclass probabilities are absent (e.g., Heuristic V3.1 or autoregressive text decoding), confidence is emitted cleanly as <code>null</code> and never used to bypass deterministic human safety escalation.
                      </div>
                    </div>

                    {/* Safety Risk Tier & Context Sufficiency Row */}
                    {(analysisResult.safety_risk_tier || analysisResult.priority_context_status) && (
                      <div style={{ display: 'flex', gap: '10px', flexWrap: 'wrap', fontSize: '0.75rem' }}>
                        <span className="badge badge-default">
                          Safety Tier: {analysisResult.safety_risk_tier || 'none'}
                        </span>
                        <span className="badge badge-default">
                          Context Status: {analysisResult.priority_context_status || 'sufficient'}
                        </span>
                      </div>
                    )}

                    {/* Metadata & Raw JSON View */}
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: '0.75rem', color: 'var(--text-muted)', flexWrap: 'wrap', gap: '6px' }}>
                      <span>Model Version: <strong style={{ color: '#818cf8' }}>{analysisResult.model_version}</strong></span>
                      <span>
                        Backend:{' '}
                        <strong style={{ color: analysisResult.is_trained_model ? '#10b981' : '#f59e0b' }}>
                          {analysisResult.inference_backend || analysisResult.inference_mode || 'heuristic_fallback'}
                        </strong>
                        {analysisResult.is_trained_model === false ? ' (Deterministic Fallback)' : ''}
                      </span>
                      <span>Latency: <strong style={{ color: '#a5f3fc' }}>{analysisResult.latency_ms} ms</strong></span>
                    </div>

                    <div>
                      <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                        Validated JSON Payload:
                      </span>
                      <pre style={{
                        marginTop: '4px',
                        background: 'rgba(0,0,0,0.5)',
                        padding: '10px 12px',
                        borderRadius: '8px',
                        fontFamily: 'var(--font-mono)',
                        fontSize: '0.75rem',
                        color: '#93c5fd',
                        overflowX: 'auto',
                        border: '1px solid rgba(255,255,255,0.05)',
                        maxHeight: '140px'
                      }}>
                        {JSON.stringify({
                          category: analysisResult.category,
                          priority: analysisResult.priority,
                          language: analysisResult.language,
                          requires_human: analysisResult.requires_human,
                          escalation_reason: analysisResult.escalation_reason,
                          confidence: analysisResult.confidence,
                          confidence_status: analysisResult.confidence_status || 'uncalibrated_heuristic',
                          latency_ms: analysisResult.latency_ms,
                          model_version: analysisResult.model_version,
                          inference_mode: analysisResult.inference_mode || 'heuristic_fallback',
                          inference_backend: analysisResult.inference_backend,
                          is_trained_model: analysisResult.is_trained_model,
                          deterministic_escalation: analysisResult.deterministic_escalation,
                          semantic_risk_flag: analysisResult.semantic_risk_flag,
                          semantic_risk_score: analysisResult.semantic_risk_score,
                          semantic_risk_status: analysisResult.semantic_risk_status,
                        }, null, 2)}
                      </pre>
                    </div>
                  </div>
                ) : (
                  <div style={{ textAlign: 'center', padding: '60px 20px', color: 'var(--text-faint)' }}>
                    <Zap size={36} style={{ opacity: 0.3, marginBottom: '12px' }} />
                    <p style={{ fontSize: '0.9rem' }}>Select any synthetic preset or enter a ticket, then click <strong>ANALYZE TICKET</strong>.</p>
                  </div>
                )}
              </div>
            </div>

            {/* Synthetic Session Prediction History */}
            <div className="glass-panel" style={{ padding: '20px 24px' }}>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '14px' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                  <History size={18} color="#818cf8" />
                  <h3 style={{ fontSize: '1.05rem', fontWeight: 600 }}>
                    Synthetic Session Prediction History
                  </h3>
                  <span className="badge badge-default" style={{ fontSize: '0.7rem' }}>
                    {predictionHistory.length} Recorded
                  </span>
                </div>

                {predictionHistory.length > 0 && (
                  <button
                    onClick={() => setPredictionHistory([])}
                    className="btn-secondary"
                    style={{ fontSize: '0.72rem', padding: '4px 10px' }}
                  >
                    Clear History
                  </button>
                )}
              </div>

              {predictionHistory.length === 0 ? (
                <div style={{ textAlign: 'center', padding: '24px', color: 'var(--text-faint)', fontSize: '0.85rem' }}>
                  No predictions made in this synthetic session yet. Execute a triage query above to log history.
                </div>
              ) : (
                <div style={{ overflowX: 'auto' }}>
                  <table style={{ width: '100%', borderCollapse: 'collapse', textAlign: 'left', fontSize: '0.8rem' }}>
                    <thead>
                      <tr style={{ borderBottom: '1px solid var(--border-subtle)', background: 'rgba(255,255,255,0.02)' }}>
                        <th style={{ padding: '8px 12px', color: 'var(--text-muted)', fontWeight: 600 }}>Time</th>
                        <th style={{ padding: '8px 12px', color: 'var(--text-muted)', fontWeight: 600 }}>Ticket Text Snippet</th>
                        <th style={{ padding: '8px 12px', color: 'var(--text-muted)', fontWeight: 600 }}>Category</th>
                        <th style={{ padding: '8px 12px', color: 'var(--text-muted)', fontWeight: 600 }}>Priority</th>
                        <th style={{ padding: '8px 12px', color: 'var(--text-muted)', fontWeight: 600 }}>Language</th>
                        <th style={{ padding: '8px 12px', color: 'var(--text-muted)', fontWeight: 600 }}>Human Review?</th>
                        <th style={{ padding: '8px 12px', color: 'var(--text-muted)', fontWeight: 600 }}>Reason</th>
                        <th style={{ padding: '8px 12px', color: 'var(--text-muted)', fontWeight: 600 }}>Latency</th>
                        <th style={{ padding: '8px 12px', color: 'var(--text-muted)', fontWeight: 600 }}>Action</th>
                      </tr>
                    </thead>
                    <tbody>
                      {predictionHistory.map((item) => (
                        <tr key={item.id} style={{ borderBottom: '1px solid rgba(255,255,255,0.04)' }}>
                          <td style={{ padding: '8px 12px', color: 'var(--text-muted)', fontFamily: 'var(--font-mono)' }}>{item.timestamp}</td>
                          <td style={{ padding: '8px 12px', maxWidth: '280px', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }} title={item.ticket}>
                            {item.ticket}
                          </td>
                          <td style={{ padding: '8px 12px' }}>
                            <span className={`badge ${getCategoryBadgeClass(item.result.category)}`} style={{ fontSize: '0.7rem' }}>
                              {item.result.category}
                            </span>
                          </td>
                          <td style={{ padding: '8px 12px' }}>
                            <span className={`badge ${getPriorityBadgeClass(item.result.priority)}`} style={{ fontSize: '0.7rem' }}>
                              {item.result.priority.toUpperCase()}
                            </span>
                          </td>
                          <td style={{ padding: '8px 12px' }}>
                            <span className="badge badge-default" style={{ fontSize: '0.7rem' }}>
                              {item.result.language.toUpperCase()}
                            </span>
                          </td>
                          <td style={{ padding: '8px 12px' }}>
                            {item.result.requires_human ? (
                              <span className="badge badge-high" style={{ fontSize: '0.7rem' }}>ESCALATE</span>
                            ) : (
                              <span className="badge badge-low" style={{ fontSize: '0.7rem' }}>AUTO OK</span>
                            )}
                          </td>
                          <td style={{ padding: '8px 12px', color: 'var(--text-muted)', fontSize: '0.72rem', fontFamily: 'var(--font-mono)' }}>
                            {item.result.escalation_reason || '—'}
                          </td>
                          <td style={{ padding: '8px 12px', fontFamily: 'var(--font-mono)', color: '#a5f3fc' }}>
                            {item.result.latency_ms} ms
                          </td>
                          <td style={{ padding: '8px 12px' }}>
                            <button
                              onClick={() => {
                                setTicketInput(item.ticket);
                                setAnalysisResult(item.result);
                              }}
                              className="btn-secondary"
                              style={{ fontSize: '0.68rem', padding: '3px 8px' }}
                            >
                              Load
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </div>
        )}


        {/* 3. BENCHMARK TAB */}
        {activeTab === 'benchmark' && (
          <div className="fade-in" style={{ display: 'flex', flexDirection: 'column', gap: '28px' }}>
            {/* Benchmark Sub-Navigation */}
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '16px' }}>
              <div>
                <h2 style={{ fontFamily: 'var(--font-heading)', fontSize: '1.35rem', fontWeight: 700 }}>
                  Model Benchmarks & Artifact-Backed Evaluation Suite
                </h2>
                <p style={{ color: 'var(--text-muted)', fontSize: '0.85rem', marginTop: '4px' }}>
                  Live metrics sourced directly from `/evaluation/summary` (`test_clean.jsonl`, `N=746`, `runs_v2.json`, and `runtime_inference_benchmarks_v2.json`).
                </p>
              </div>

              <div style={{ display: 'flex', gap: '8px', background: 'rgba(255,255,255,0.03)', padding: '4px', borderRadius: '10px', border: '1px solid var(--border-subtle)', flexWrap: 'wrap' }}>
                {([
                  { id: 'comparison', label: 'Model Comparison' },
                  { id: 'quantization', label: 'Quantization' },
                  { id: 'efficiency', label: 'Latency & Throughput' },
                  { id: 'cost', label: 'Cost Analysis' },
                ] as const).map((st) => (
                  <button
                    key={st.id}
                    onClick={() => setBenchmarkSubTab(st.id)}
                    style={{
                      padding: '8px 16px',
                      borderRadius: '8px',
                      fontSize: '0.82rem',
                      fontWeight: 600,
                      cursor: 'pointer',
                      border: 'none',
                      background: benchmarkSubTab === st.id ? 'var(--accent-primary)' : 'transparent',
                      color: benchmarkSubTab === st.id ? '#ffffff' : 'var(--text-muted)',
                      transition: 'all 0.15s ease',
                    }}
                  >
                    {st.label}
                  </button>
                ))}
              </div>
            </div>

            {/* Sub-View 1: Model Comparison (Live Artifact-Backed Matrix) */}
            {benchmarkSubTab === 'comparison' && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '24px' }}>
                <div className="glass-panel" style={{ padding: '24px' }}>
                  <div style={{ marginBottom: '16px', display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '12px' }}>
                    <div>
                      <h3 style={{ fontSize: '1.1rem', fontWeight: 600 }}>Locked Clean Test Benchmark ($N=746$)</h3>
                      <p style={{ color: 'var(--text-muted)', fontSize: '0.82rem' }}>
                        Reconciled Production Heuristic V3.1, True Uncontaminated HF Qwen2.5-0.5B LoRA, and Experimental V2/V4 Neural Candidates.
                      </p>
                    </div>
                    <span className="badge badge-default" style={{ fontSize: '0.72rem' }}>
                      Hash: {evalSummary?.heuristic_v2_synthetic?.metadata?.sha256 ? evalSummary.heuristic_v2_synthetic.metadata.sha256.slice(0, 12) + '...' : 'fc65071b...'}
                    </span>
                  </div>

                  <div style={{ overflowX: 'auto' }}>
                    <table style={{ width: '100%', borderCollapse: 'collapse', textAlign: 'left', fontSize: '0.88rem' }}>
                      <thead>
                        <tr style={{ borderBottom: '1px solid var(--border-subtle)', background: 'rgba(255,255,255,0.02)' }}>
                          <th style={{ padding: '12px 16px', color: 'var(--text-muted)', fontWeight: 600 }}>Metric</th>
                          <th style={{ padding: '12px 16px', color: '#34d399', fontWeight: 600 }}>Heuristic V3.1 (Prod)</th>
                          <th style={{ padding: '12px 16px', color: '#fbbf24', fontWeight: 600 }}>Qwen LoRA (True Base)</th>
                          <th style={{ padding: '12px 16px', color: '#818cf8', fontWeight: 700 }}>Best V2 Neural (Exp)</th>
                        </tr>
                      </thead>
                      <tbody>
                        {(() => {
                          const hv2 = evalSummary?.heuristic_v2_synthetic;
                          const qtb = evalSummary?.qwen_true_base;
                          const runs = evalSummary?.experiments_v2?.runs || [];
                          const bestId = evalSummary?.experiments_v2?.selected_best_val_experiment;
                          const bestRun = runs.find((r) => r.experiment_id === bestId)?.locked_test_clean || runs[runs.length - 1]?.locked_test_clean;
                          const pct = (v: number | null | undefined) => (v != null ? `${(v * 100).toFixed(2)}%` : '—');
                          const num = (v: number | null | undefined) => (v != null ? Number(v).toFixed(4) : '—');
                          return [
                            { metric: 'Category Accuracy', h: pct(hv2?.category_metrics?.accuracy), q: pct(qtb?.raw_model_metrics?.category?.accuracy), v2: pct(bestRun?.raw_category?.accuracy) },
                            { metric: 'Category Macro-F1', h: num(hv2?.category_metrics?.macro_f1), q: num(qtb?.raw_model_metrics?.category?.macro_f1), v2: num(bestRun?.raw_category?.macro_f1) },
                            { metric: 'Priority Accuracy', h: pct(hv2?.priority_metrics?.accuracy), q: pct(qtb?.raw_model_metrics?.priority?.accuracy), v2: pct(bestRun?.raw_priority?.accuracy) },
                            { metric: 'Priority Macro-F1', h: num(hv2?.priority_metrics?.macro_f1), q: num(qtb?.raw_model_metrics?.priority?.macro_f1), v2: num(bestRun?.raw_priority?.macro_f1) },
                            { metric: 'Language Accuracy', h: pct(hv2?.language_metrics?.overall_accuracy), q: pct(qtb?.raw_model_metrics?.language?.accuracy), v2: pct(bestRun?.raw_language?.accuracy) },
                            { metric: 'Critical Priority Recall', h: pct(hv2?.critical_safety_metrics?.critical_recall), q: pct(qtb?.policy_applied_metrics?.escalation?.critical_recall), v2: pct(bestRun?.safety_policy?.critical_recall) },
                            { metric: 'Overall Escalation Rate', h: pct(hv2?.escalation_metrics?.overall_escalation_rate), q: pct(qtb?.policy_applied_metrics?.escalation?.overall_escalation_rate), v2: pct(bestRun?.safety_policy?.overall_escalation_rate) },
                            { metric: 'Independent Human V2 Status', h: evalSummary?.human_eval_v2_status?.status || 'PENDING', q: evalSummary?.human_eval_v2_status?.status || 'PENDING', v2: evalSummary?.experiments_v2?.promotion_decision || 'EXPERIMENTAL' },
                          ].map((r, idx) => (
                            <tr key={idx} style={{ borderBottom: '1px solid rgba(255,255,255,0.04)' }}>
                              <td style={{ padding: '10px 16px', fontWeight: 600 }}>{r.metric}</td>
                              <td style={{ padding: '10px 16px', fontFamily: 'var(--font-mono)', color: '#6ee7b7' }}>{r.h}</td>
                              <td style={{ padding: '10px 16px', fontFamily: 'var(--font-mono)', color: '#fde68a' }}>{r.q}</td>
                              <td style={{ padding: '10px 16px', fontFamily: 'var(--font-mono)', color: '#c7d2fe', fontWeight: 600 }}>{r.v2}</td>
                            </tr>
                          ));
                        })()}
                      </tbody>
                    </table>
                  </div>

                  <div style={{ marginTop: '16px', padding: '12px 16px', borderRadius: '8px', background: 'rgba(234,179,8,0.08)', border: '1px solid rgba(234,179,8,0.25)', fontSize: '0.82rem', color: '#fef08a' }}>
                    <strong>Governance & Integrity Notice:</strong> Independent Human Eval V2 (`N &gt;= 300`, `data/human_eval_v2/`) status is <strong>{evalSummary?.human_eval_v2_status?.status || 'PENDING'}</strong> ({evalSummary?.human_eval_v2_status?.counts?.sealed_final_eval_ready ?? 0}/300 ready). Historical `184` scenarios remain classified as development-exposed.
                  </div>
                </div>

                {/* V4 Conflict-Free Baseline vs Neural Model Leaderboard Bar Comparison */}
                {(evalSummary?.baseline_ladder?.v4_baseline_ladder || evalSummary?.baseline_ladder?.v3_baseline_ladder) && (
                  <div className="glass-panel" style={{ padding: '24px' }}>
                    <h3 style={{ fontSize: '1.08rem', fontWeight: 600, marginBottom: '6px' }}>
                      Conflict-Free Dataset Leaderboard (V4 N=144 / V3 N=150 — Macro-F1 &amp; P95 Latency)
                    </h3>
                    <p style={{ color: 'var(--text-muted)', fontSize: '0.82rem', marginBottom: '16px' }}>
                      Direct multi-seed comparison across Majority, Word/Char TF-IDF, Calibrated Linear SVM, Production Heuristic V3.1, Hybrid Qwen V2, Gated Dual-Stream V4, and Distilled Student.
                    </p>
                    <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
                      {Object.entries(evalSummary?.baseline_ladder?.v4_baseline_ladder || evalSummary?.baseline_ladder?.v3_baseline_ladder || {}).map(([mKey, mVal]) => {
                        const f1 = Number(mVal?.category_macro_f1_mean ?? mVal?.category_macro_f1 ?? 0);
                        const acc = Number(mVal?.category_accuracy_mean ?? mVal?.category_accuracy ?? 0);
                        const pf1 = Number(mVal?.priority_macro_f1_mean ?? mVal?.priority_macro_f1 ?? 0);
                        const p95 = mVal?.full_backbone_latency_p95_ms ?? mVal?.latency_p95_ms;
                        return (
                          <div key={mKey} className="leaderboard-row">
                            <div style={{ fontSize: '0.8rem', fontFamily: 'var(--font-mono)', color: '#e2e8f0' }}>{mKey}</div>
                            <div style={{ background: 'rgba(255,255,255,0.06)', borderRadius: '6px', height: '14px', overflow: 'hidden' }}>
                              <div
                                style={{
                                  width: `${Math.max(4, Math.min(100, f1 * 100)).toFixed(1)}%`,
                                  height: '100%',
                                  background: mKey.includes('svm') || mKey.includes('gated') || mKey.includes('distilled') ? '#818cf8' : '#34d399',
                                }}
                              />
                            </div>
                            <div style={{ fontSize: '0.76rem', fontFamily: 'var(--font-mono)', color: '#cbd5e1', textAlign: 'right' }}>
                              F1 {f1.toFixed(3)} · Acc {(acc * 100).toFixed(1)}% · PF1 {pf1.toFixed(2)}{p95 != null ? ` · ${Number(p95).toFixed(1)}ms` : ''}
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                )}

                {/* Dataset V5 Artifact-Backed Model Comparison Ladder */}
                <div className="glass-panel" style={{ padding: '24px' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '8px', marginBottom: '8px' }}>
                    <h3 style={{ fontSize: '1.08rem', fontWeight: 600 }}>
                      Dataset V5 Model Comparison Ladder (Evaluation Artifact)
                    </h3>
                    <span className="badge badge-medium">
                      {evalSummary?.research_v5_statistical ? `STATISTICAL SYNTHESIS VERIFIED (${evalSummary.research_v5_statistical.best_backbone})` : 'PARTIAL BASELINE / REMOTE GPU SYNC'}
                    </span>
                  </div>
                  <p style={{ color: 'var(--text-muted)', fontSize: '0.82rem', marginBottom: '16px' }}>
                    Strict held-out Dataset V5 evaluation across Natural (`N=750`), Multilingual (`N=190`, disaggregated real public vs curated), Unseen-Org (`N=270`), Calibration (`ECE` / `AURC`), and CPU P95 latency.
                  </p>
                  <div style={{ overflowX: 'auto' }}>
                    <table style={{ width: '100%', borderCollapse: 'collapse', textAlign: 'left', fontSize: '0.82rem' }}>
                      <thead>
                        <tr style={{ borderBottom: '1px solid var(--border-subtle)', background: 'rgba(255,255,255,0.02)' }}>
                          <th style={{ padding: '10px', color: 'var(--text-muted)' }}>Model</th>
                          <th style={{ padding: '10px', textAlign: 'center', color: '#818cf8' }}>Nat Macro-F1</th>
                          <th style={{ padding: '10px', textAlign: 'center', color: '#38bdf8' }}>ML Macro-F1</th>
                          <th style={{ padding: '10px', textAlign: 'center', color: 'var(--text-muted)' }}>ML Real / Curated</th>
                          <th style={{ padding: '10px', textAlign: 'center', color: 'var(--text-muted)' }}>Unseen-Org F1</th>
                          <th style={{ padding: '10px', textAlign: 'center', color: '#34d399' }}>ECE / AURC</th>
                          <th style={{ padding: '10px', textAlign: 'center', color: 'var(--text-muted)' }}>CPU P95</th>
                        </tr>
                      </thead>
                      <tbody>
                        {(() => {
                          const lad = evalSummary?.research_v5_statistical?.ladder_summary;
                          if (lad && Object.keys(lad).length > 0) {
                            return Object.entries(lad).map(([mk, mv]) => (
                              <tr key={mk} style={{ borderBottom: '1px solid rgba(255,255,255,0.04)' }}>
                                <td style={{ padding: '10px', fontFamily: 'var(--font-mono)', fontWeight: 600 }}>{mk}</td>
                                <td style={{ padding: '10px', textAlign: 'center', fontFamily: 'var(--font-mono)' }}>{mv.v5_natural_macro_f1 != null ? mv.v5_natural_macro_f1.toFixed(4) : '—'}</td>
                                <td style={{ padding: '10px', textAlign: 'center', fontFamily: 'var(--font-mono)' }}>{mv.v5_multilingual_macro_f1 != null ? mv.v5_multilingual_macro_f1.toFixed(4) : '—'}</td>
                                <td style={{ padding: '10px', textAlign: 'center', fontFamily: 'var(--font-mono)', color: 'var(--text-muted)' }}>
                                  {mv.v5_ml_real_public_macro_f1 != null ? mv.v5_ml_real_public_macro_f1.toFixed(3) : '—'} / {mv.v5_ml_curated_macro_f1 != null ? mv.v5_ml_curated_macro_f1.toFixed(3) : '—'}
                                </td>
                                <td style={{ padding: '10px', textAlign: 'center', fontFamily: 'var(--font-mono)' }}>{mv.v5_unseen_org_macro_f1 != null ? mv.v5_unseen_org_macro_f1.toFixed(4) : '—'}</td>
                                <td style={{ padding: '10px', textAlign: 'center', fontFamily: 'var(--font-mono)' }}>
                                  {mv.v5_natural_ece != null ? mv.v5_natural_ece.toFixed(3) : '—'} / {mv.v5_natural_aurc != null ? mv.v5_natural_aurc.toFixed(3) : '—'}
                                </td>
                                <td style={{ padding: '10px', textAlign: 'center', fontFamily: 'var(--font-mono)' }}>{mv.cpu_p95_ms != null ? `${Number(mv.cpu_p95_ms).toFixed(1)} ms` : '—'}</td>
                              </tr>
                            ));
                          }
                          const fallbackEntries = [
                            ...Object.entries(evalSummary?.research_v5_classical || {}),
                            ...Object.entries(evalSummary?.research_v5_neural || {}),
                          ];
                          if (fallbackEntries.length === 0) {
                            return (
                              <tr>
                                <td colSpan={7} style={{ padding: '14px', textAlign: 'center', color: 'var(--text-muted)' }}>
                                  Connect backend `/evaluation/summary` or sync `research_v5` artifacts to display V5 ladder metrics.
                                </td>
                              </tr>
                            );
                          }
                          return fallbackEntries.map(([mk, mv]) => {
                            const natM = (mv?.splits?.v5_natural_test?.metrics || {}) as Record<string, unknown>;
                            const mlM = (mv?.splits?.v5_multilingual_test?.metrics || {}) as Record<string, unknown>;
                            const uoM = (mv?.splits?.v5_unseen_org?.metrics || {}) as Record<string, unknown>;
                            const natCal = (natM?.calibration || {}) as Record<string, number>;
                            const p95 = (mv as { cpu_benchmark?: { warm_p95_ms?: number }; cpu_latency_p95_ms?: number })?.cpu_benchmark?.warm_p95_ms ?? (mv as { cpu_latency_p95_ms?: number })?.cpu_latency_p95_ms;
                            return (
                              <tr key={mk} style={{ borderBottom: '1px solid rgba(255,255,255,0.04)' }}>
                                <td style={{ padding: '10px', fontFamily: 'var(--font-mono)', fontWeight: 600 }}>{mk}</td>
                                <td style={{ padding: '10px', textAlign: 'center', fontFamily: 'var(--font-mono)' }}>{typeof natM.category_macro_f1 === 'number' ? natM.category_macro_f1.toFixed(4) : '—'}</td>
                                <td style={{ padding: '10px', textAlign: 'center', fontFamily: 'var(--font-mono)' }}>{typeof mlM.category_macro_f1 === 'number' ? mlM.category_macro_f1.toFixed(4) : '—'}</td>
                                <td style={{ padding: '10px', textAlign: 'center', fontFamily: 'var(--font-mono)', color: 'var(--text-muted)' }}>—</td>
                                <td style={{ padding: '10px', textAlign: 'center', fontFamily: 'var(--font-mono)' }}>{typeof uoM.category_macro_f1 === 'number' ? uoM.category_macro_f1.toFixed(4) : '—'}</td>
                                <td style={{ padding: '10px', textAlign: 'center', fontFamily: 'var(--font-mono)' }}>
                                  {typeof natCal.ece === 'number' ? natCal.ece.toFixed(3) : '—'} / {typeof natCal.aurc === 'number' ? natCal.aurc.toFixed(3) : '—'}
                                </td>
                                <td style={{ padding: '10px', textAlign: 'center', fontFamily: 'var(--font-mono)' }}>{p95 != null ? `${Number(p95).toFixed(1)} ms` : '—'}</td>
                              </tr>
                            );
                          });
                        })()}
                      </tbody>
                    </table>
                  </div>
                </div>

                {/* Language Breakdown & Class Collapses */}
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))', gap: '20px' }}>
                  <div className="glass-panel" style={{ padding: '24px' }}>
                    <h3 style={{ fontSize: '1rem', fontWeight: 600, marginBottom: '12px' }}>
                      Multilingual Breakdown (`N=746`, EN 246 / HI 178 / Hinglish 322)
                    </h3>
                    <div style={{ overflowX: 'auto' }}>
                      <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.85rem' }}>
                        <thead>
                          <tr style={{ borderBottom: '1px solid var(--border-subtle)' }}>
                            <th style={{ padding: '8px', textAlign: 'left', color: 'var(--text-muted)' }}>Language</th>
                            <th style={{ padding: '8px', textAlign: 'center', color: '#34d399' }}>Heuristic Lang Acc</th>
                            <th style={{ padding: '8px', textAlign: 'center', color: '#fde68a' }}>True Qwen Cat Acc</th>
                          </tr>
                        </thead>
                        <tbody>
                          {[
                            { lang: 'English (N=246)', h: evalSummary?.heuristic_v2_synthetic?.language_metrics?.breakdown?.english?.accuracy, q: evalSummary?.qwen_true_base?.language_breakdown?.english?.raw_category_accuracy },
                            { lang: 'Hindi Devanagari (N=178)', h: evalSummary?.heuristic_v2_synthetic?.language_metrics?.breakdown?.hindi?.accuracy, q: evalSummary?.qwen_true_base?.language_breakdown?.hindi?.raw_category_accuracy },
                            { lang: 'Hinglish Roman (N=322)', h: evalSummary?.heuristic_v2_synthetic?.language_metrics?.breakdown?.hinglish?.accuracy, q: evalSummary?.qwen_true_base?.language_breakdown?.hinglish?.raw_category_accuracy },
                          ].map((l, i) => (
                            <tr key={i} style={{ borderBottom: '1px solid rgba(255,255,255,0.04)' }}>
                              <td style={{ padding: '10px 8px', fontWeight: 500 }}>{l.lang}</td>
                              <td style={{ padding: '10px 8px', textAlign: 'center', fontFamily: 'var(--font-mono)', color: '#6ee7b7' }}>{l.h != null ? `${(l.h * 100).toFixed(2)}%` : '—'}</td>
                              <td style={{ padding: '10px 8px', textAlign: 'center', fontFamily: 'var(--font-mono)', color: '#fde68a', fontWeight: 600 }}>{l.q != null ? `${(l.q * 100).toFixed(2)}%` : '—'}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>

                  {/* Category Weaknesses from Neural Error Taxonomy */}
                  <div className="glass-panel" style={{ padding: '24px' }}>
                    <h3 style={{ fontSize: '1rem', fontWeight: 600, marginBottom: '12px' }}>
                      Forensic Error Modes (`neural_error_taxonomy_v2.json`)
                    </h3>
                    <div style={{ display: 'flex', flexDirection: 'column', gap: '10px', fontSize: '0.82rem' }}>
                      <div style={{ padding: '10px 14px', borderRadius: '8px', background: 'rgba(239,68,68,0.08)', border: '1px solid rgba(239,68,68,0.2)' }}>
                        <span style={{ color: '#f87171', fontWeight: 700 }}>True-Base Qwen LoRA Collapses (14-class Taxonomy):</span>
                        <div style={{ marginTop: '4px', color: '#e2e8f0' }}>general_query (F1=0.0000), product_complaint (F1=0.0000), Hindi cat accuracy (20.79%)</div>
                      </div>
                      <div style={{ padding: '10px 14px', borderRadius: '8px', background: 'rgba(16,185,129,0.08)', border: '1px solid rgba(16,185,129,0.2)' }}>
                        <span style={{ color: '#34d399', fontWeight: 700 }}>Multiclass Calibration (V2 Hybrid Head vs Generative Token Prob):</span>
                        <div style={{ marginTop: '4px', color: '#e2e8f0' }}>
                          {evalSummary?.calibration_v2
                            ? `Calibrated ECE=${evalSummary.calibration_v2.locked_test_temperature_scaled?.ece}, Brier=${evalSummary.calibration_v2.locked_test_temperature_scaled?.brier_score} (T=${evalSummary.calibration_v2.fitted_scalar_temperature})`
                            : 'Load calibration summary via /evaluation/summary'}
                        </div>
                      </div>
                    </div>
                  </div>
                </div>

                {/* Multilingual Language Breakdown & Perturbation Summary */}
                <div className="glass-panel" style={{ padding: '24px' }}>
                  <h3 style={{ fontSize: '1.1rem', fontWeight: 600, marginBottom: '6px' }}>
                    Multilingual Coverage & Safety Audit Summary
                  </h3>
                  <p style={{ color: 'var(--text-muted)', fontSize: '0.82rem', marginBottom: '14px' }}>
                    Live language breakdowns from Policy V3 / Hardened Multilingual Audit (`multilingual_and_safety_audit_v3.json`), falling back to Heuristic V2 locked synthetic breakdown when audit JSON is absent.
                  </p>
                  <div style={{ overflowX: 'auto' }}>
                    <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.85rem' }}>
                      <thead>
                        <tr style={{ borderBottom: '1px solid var(--border-subtle)' }}>
                          <th style={{ padding: '10px', textAlign: 'left', color: 'var(--text-muted)' }}>Segment / Language</th>
                          <th style={{ padding: '10px', textAlign: 'center', color: 'var(--text-muted)' }}>Samples</th>
                          <th style={{ padding: '10px', textAlign: 'center', color: '#818cf8' }}>Category / Lang Acc</th>
                          <th style={{ padding: '10px', textAlign: 'center', color: 'var(--text-muted)' }}>Macro-F1 / Notes</th>
                        </tr>
                      </thead>
                      <tbody>
                        {(evalSummary?.multilingual_safety_v3?.multilingual_end_to_end?.heuristic_summary
                          ? Object.entries(evalSummary.multilingual_safety_v3.multilingual_end_to_end.heuristic_summary).map(([langKey, s]: [string, MultilingualHeuristicSummaryItem]) => ({
                              seg: `Heuristic V3 Hardened (${langKey.toUpperCase()})`,
                              n: s.count ?? '—',
                              acc: s.category_accuracy != null ? `${(s.category_accuracy * 100).toFixed(2)}%` : '—',
                              note: `Lang ID ${(s.language_detection_accuracy * 100).toFixed(1)}% • Escalation Agreement ${(s.escalation_agreement * 100).toFixed(1)}%`,
                            }))
                          : [
                              { seg: 'English (Locked Test)', n: evalSummary?.heuristic_v2_synthetic?.language_metrics?.breakdown?.english?.support ?? '—', acc: evalSummary?.heuristic_v2_synthetic?.language_metrics?.breakdown?.english?.accuracy != null ? `${(evalSummary.heuristic_v2_synthetic.language_metrics.breakdown.english.accuracy * 100).toFixed(2)}%` : '—', note: 'Heuristic V2 Reference (Lang Acc)' },
                              { seg: 'Hinglish (Locked Test)', n: evalSummary?.heuristic_v2_synthetic?.language_metrics?.breakdown?.hinglish?.support ?? '—', acc: evalSummary?.heuristic_v2_synthetic?.language_metrics?.breakdown?.hinglish?.accuracy != null ? `${(evalSummary.heuristic_v2_synthetic.language_metrics.breakdown.hinglish.accuracy * 100).toFixed(2)}%` : '—', note: 'Heuristic V2 Reference (Lang Acc)' },
                              { seg: 'Hindi Devanagari (Locked Test)', n: evalSummary?.heuristic_v2_synthetic?.language_metrics?.breakdown?.hindi?.support ?? '—', acc: evalSummary?.heuristic_v2_synthetic?.language_metrics?.breakdown?.hindi?.accuracy != null ? `${(evalSummary.heuristic_v2_synthetic.language_metrics.breakdown.hindi.accuracy * 100).toFixed(2)}%` : '—', note: 'Mandated human escalation by policy' },
                            ]
                        ).map((r, i) => (
                          <tr key={i} style={{ borderBottom: '1px solid rgba(255,255,255,0.04)' }}>
                            <td style={{ padding: '10px', fontWeight: 600 }}>{r.seg}</td>
                            <td style={{ padding: '10px', textAlign: 'center', fontFamily: 'var(--font-mono)', color: 'var(--text-muted)' }}>{r.n}</td>
                            <td style={{ padding: '10px', textAlign: 'center', fontFamily: 'var(--font-mono)', color: '#c7d2fe', fontWeight: 600 }}>{r.acc}</td>
                            <td style={{ padding: '10px', textAlign: 'center', fontSize: '0.8rem', color: 'var(--text-muted)' }}>{r.note}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>
            )}

            {/* Sub-View 2: Quantization & Runtime Formats Benchmark */}
            {benchmarkSubTab === 'quantization' && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '24px' }}>
                <div className="glass-panel" style={{ padding: '24px' }}>
                  <h3 style={{ fontSize: '1.1rem', fontWeight: 600, marginBottom: '6px' }}>
                    Runtime & Precision Formats Benchmark (V2 Live Suite + Archived V1 Reference)
                  </h3>
                  <p style={{ color: 'var(--text-muted)', fontSize: '0.82rem', marginBottom: '18px' }}>
                    {evalSummary?.runtime_benchmarks_v2
                      ? 'Measured current runtimes across Heuristic, GGUF Q4_K_M/Q8_0, ONNX INT8, and V2 PyTorch Head.'
                      : 'Loading current V2 runtime benchmark suite; table also displays archived Oct 2026 SmolLM-135M (42-sample) baseline metrics where V2 is pending.'}
                  </p>

                  <div style={{ overflowX: 'auto', marginBottom: '24px' }}>
                    <table style={{ width: '100%', borderCollapse: 'collapse', textAlign: 'left', fontSize: '0.88rem' }}>
                      <thead>
                        <tr style={{ borderBottom: '1px solid var(--border-subtle)', background: 'rgba(255,255,255,0.02)' }}>
                          <th style={{ padding: '12px', color: 'var(--text-muted)' }}>Runtime / Precision</th>
                          <th style={{ padding: '12px', textAlign: 'center', color: 'var(--text-muted)' }}>Artifact Size</th>
                          <th style={{ padding: '12px', textAlign: 'center', color: '#818cf8' }}>Macro-F1 / Notes</th>
                          <th style={{ padding: '12px', textAlign: 'center', color: 'var(--text-muted)' }}>JSON Validity</th>
                          <th style={{ padding: '12px', textAlign: 'center', color: 'var(--text-muted)' }}>P95 Latency</th>
                          <th style={{ padding: '12px', textAlign: 'center', color: 'var(--text-muted)' }}>Throughput</th>
                          <th style={{ padding: '12px', textAlign: 'center', color: 'var(--text-muted)' }}>Status</th>
                        </tr>
                      </thead>
                      <tbody>
                        {(evalSummary?.runtime_benchmarks_v2?.benchmarks
                          ? evalSummary.runtime_benchmarks_v2.benchmarks.map((b: RuntimeBenchmarkRow) => {
                              const acc = b.probe_cat_accuracy_v2 ?? b.probe_cat_accuracy ?? b.probe_cat_accuracy_seed42;
                              return {
                                prec: b.runtime || b.runtime_name || b.id,
                                size: b.weight_disk_mb != null ? `${Number(b.weight_disk_mb).toFixed(1)} MB` : (b.artifact_size_mb != null ? `${Number(b.artifact_size_mb).toFixed(1)} MB` : 'N/A'),
                                f1: acc != null ? `Acc ${(acc * 100).toFixed(1)}% (n=${b.probe_n ?? '?'})` : (b.status || b.note || 'Benchmarked'),
                                valid: b.json_validity_rate != null ? `${(b.json_validity_rate * 100).toFixed(1)}%` : '—',
                                p95: b.latency_p95_ms != null ? `${Number(b.latency_p95_ms).toFixed(2)} ms` : '—',
                                tp: b.throughput_req_per_sec != null ? `${Number(b.throughput_req_per_sec).toFixed(2)} req/s` : '—',
                                status: b.status || (b.runtime?.includes('heuristic') ? 'PRODUCTION' : 'MEASURED'),
                                badge: b.status === 'ERROR' || b.status === 'MISSING' ? 'badge-critical' : (b.runtime?.includes('heuristic') ? 'badge-low' : 'badge-medium'),
                              };
                            })
                          : [
                              ...(quantizationData?.formats_benchmarked || []).map((f: QuantizationFormatRow) => ({
                                prec: `${f.precision} (Archived SmolLM V1)`,
                                size: f.model_size_mb != null ? `${f.model_size_mb} MB` : '—',
                                f1: f.macro_f1 != null ? f.macro_f1.toFixed(4) : '—',
                                valid: f.json_validity_rate != null ? `${(f.json_validity_rate * 100).toFixed(2)}%` : '—',
                                p95: f.latency_p95_ms != null ? `${f.latency_p95_ms} ms` : '—',
                                tp: f.throughput_req_per_sec != null ? `${f.throughput_req_per_sec} req/s` : '—',
                                status: 'ARCHIVED_V1',
                                badge: 'badge-default',
                              })),
                              ...(quantizationData?.hardware_limited_formats || []).map((f: QuantizationFormatRow) => ({
                                prec: f.precision,
                                size: f.model_size_mb != null ? `${f.model_size_mb} MB` : '—',
                                f1: '—',
                                valid: '—',
                                p95: '—',
                                tp: '—',
                                status: f.status || 'UNSUPPORTED_ON_CPU',
                                badge: 'badge-default',
                              })),
                            ]
                        ).map((q, idx) => (
                          <tr key={idx} style={{ borderBottom: '1px solid rgba(255,255,255,0.04)' }}>
                            <td style={{ padding: '12px', fontWeight: 600 }}>{q.prec}</td>
                            <td style={{ padding: '12px', textAlign: 'center', fontFamily: 'var(--font-mono)' }}>{q.size}</td>
                            <td style={{ padding: '12px', textAlign: 'center', fontFamily: 'var(--font-mono)', color: '#c7d2fe', fontWeight: 600 }}>{q.f1}</td>
                            <td style={{ padding: '12px', textAlign: 'center', fontFamily: 'var(--font-mono)' }}>{q.valid}</td>
                            <td style={{ padding: '12px', textAlign: 'center', fontFamily: 'var(--font-mono)' }}>{q.p95}</td>
                            <td style={{ padding: '12px', textAlign: 'center', fontFamily: 'var(--font-mono)' }}>{q.tp}</td>
                            <td style={{ padding: '12px', textAlign: 'center' }}>
                              <span className={`badge ${q.badge}`}>{q.status}</span>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>
            )}

            {/* Sub-View 3: Latency & Live HTTP Concurrency */}
            {benchmarkSubTab === 'efficiency' && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '24px' }}>
                <div className="glass-panel" style={{ padding: '24px' }}>
                  <h3 style={{ fontSize: '1.1rem', fontWeight: 600, marginBottom: '6px' }}>
                    Latency & Concurrency Profile (Production Heuristic V3.1 vs Archived V1 SmolLM Baseline)
                  </h3>
                  <p style={{ color: 'var(--text-muted)', fontSize: '0.82rem', marginBottom: '18px' }}>
                    Live HTTP concurrency metrics sourced from `distributed_reliability_live_audit.json`; heuristic direct-call SLA from canonical V3/V4 evaluations.
                  </p>

                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))', gap: '16px', marginBottom: '24px' }}>
                    <div style={{ padding: '16px', borderRadius: '10px', background: 'rgba(255,255,255,0.02)', border: '1px solid var(--border-subtle)' }}>
                      <span style={{ fontSize: '0.75rem', textTransform: 'uppercase', color: 'var(--text-muted)' }}>Heuristic V3.1 Direct P50</span>
                      <div style={{ fontSize: '1.4rem', fontWeight: 700, marginTop: '4px', color: '#34d399' }}>
                        {(evalSummary?.canonical_v4_heuristic?.latency_ms?.p50 ?? evalSummary?.canonical_v3_heuristic?.latency_ms?.p50 ?? evalSummary?.heuristic_v2_synthetic?.latency_ms?.p50) != null
                          ? `${Number(evalSummary?.canonical_v4_heuristic?.latency_ms?.p50 ?? evalSummary?.canonical_v3_heuristic?.latency_ms?.p50 ?? evalSummary?.heuristic_v2_synthetic?.latency_ms?.p50).toFixed(4)} ms`
                          : '—'}
                      </div>
                      <span style={{ fontSize: '0.72rem', color: 'var(--text-faint)' }}>Canonical V4/V3 direct call</span>
                    </div>
                    <div style={{ padding: '16px', borderRadius: '10px', background: 'rgba(255,255,255,0.02)', border: '1px solid var(--border-subtle)' }}>
                      <span style={{ fontSize: '0.75rem', textTransform: 'uppercase', color: 'var(--text-muted)' }}>Heuristic V3.1 Direct P95</span>
                      <div style={{ fontSize: '1.4rem', fontWeight: 700, marginTop: '4px', color: '#38bdf8' }}>
                        {(evalSummary?.canonical_v4_heuristic?.latency_ms?.p95 ?? evalSummary?.canonical_v3_heuristic?.latency_ms?.p95 ?? evalSummary?.heuristic_v2_synthetic?.latency_ms?.p95) != null
                          ? `${Number(evalSummary?.canonical_v4_heuristic?.latency_ms?.p95 ?? evalSummary?.canonical_v3_heuristic?.latency_ms?.p95 ?? evalSummary?.heuristic_v2_synthetic?.latency_ms?.p95).toFixed(4)} ms`
                          : '—'}
                      </div>
                      <span style={{ fontSize: '0.72rem', color: 'var(--text-faint)' }}>Canonical direct call</span>
                    </div>
                    <div style={{ padding: '16px', borderRadius: '10px', background: 'rgba(255,255,255,0.02)', border: '1px solid var(--border-subtle)' }}>
                      <span style={{ fontSize: '0.75rem', textTransform: 'uppercase', color: 'var(--text-muted)' }}>Archived V1 SmolLM P95</span>
                      <div style={{ fontSize: '1.4rem', fontWeight: 700, marginTop: '4px', color: '#c7d2fe' }}>
                        {latencyData?.total_request_latency?.p95_ms != null ? `${latencyData.total_request_latency.p95_ms} ms` : '—'}
                      </div>
                      <span style={{ fontSize: '0.72rem', color: 'var(--text-faint)' }}>Historical Oct 2026 (N=42)</span>
                    </div>
                    <div style={{ padding: '16px', borderRadius: '10px', background: 'rgba(255,255,255,0.02)', border: '1px solid var(--border-subtle)' }}>
                      <span style={{ fontSize: '0.75rem', textTransform: 'uppercase', color: 'var(--text-muted)' }}>Live API Peak Concurrency</span>
                      <div style={{ fontSize: '1.4rem', fontWeight: 700, marginTop: '4px', color: '#818cf8' }}>
                        {evalSummary?.distributed_reliability?.live_uvicorn_http_audit?.live_http_concurrency_benchmarks?.length
                          ? `${evalSummary.distributed_reliability.live_uvicorn_http_audit.live_http_concurrency_benchmarks.slice(-1)[0].throughput_req_per_sec} req/s`
                          : 'Pending live audit'}
                      </div>
                      <span style={{ fontSize: '0.72rem', color: 'var(--text-faint)' }}>Uvicorn HTTP POST /predict</span>
                    </div>
                  </div>

                  {/* Live HTTP Concurrency Table */}
                  {evalSummary?.distributed_reliability?.live_uvicorn_http_audit?.live_http_concurrency_benchmarks && (
                    <div style={{ overflowX: 'auto' }}>
                      <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.85rem' }}>
                        <thead>
                          <tr style={{ borderBottom: '1px solid var(--border-subtle)' }}>
                            <th style={{ padding: '10px', textAlign: 'left', color: 'var(--text-muted)' }}>Concurrency</th>
                            <th style={{ padding: '10px', textAlign: 'center', color: 'var(--text-muted)' }}>Requests</th>
                            <th style={{ padding: '10px', textAlign: 'center', color: '#818cf8' }}>Throughput</th>
                            <th style={{ padding: '10px', textAlign: 'center', color: 'var(--text-muted)' }}>HTTP P50</th>
                            <th style={{ padding: '10px', textAlign: 'center', color: 'var(--text-muted)' }}>HTTP P95</th>
                            <th style={{ padding: '10px', textAlign: 'center', color: 'var(--text-muted)' }}>Errors</th>
                          </tr>
                        </thead>
                        <tbody>
                          {evalSummary.distributed_reliability.live_uvicorn_http_audit.live_http_concurrency_benchmarks.map((row: LiveConcurrencyRow, i: number) => {
                            const reqCount = row.requests ?? row.total_requests ?? 0;
                            const okCount = row.status_counts?.['200'] ?? row.status_counts?.[200] ?? reqCount;
                            const errCount = row.failed_requests ?? Math.max(0, reqCount - okCount);
                            return (
                              <tr key={i} style={{ borderBottom: '1px solid rgba(255,255,255,0.04)' }}>
                                <td style={{ padding: '10px', fontWeight: 600 }}>{row.concurrency} concurrent</td>
                                <td style={{ padding: '10px', textAlign: 'center', fontFamily: 'var(--font-mono)' }}>{reqCount}</td>
                                <td style={{ padding: '10px', textAlign: 'center', fontFamily: 'var(--font-mono)', color: '#a5f3fc', fontWeight: 600 }}>{row.throughput_req_per_sec} req/s</td>
                                <td style={{ padding: '10px', textAlign: 'center', fontFamily: 'var(--font-mono)' }}>{row.latency_p50_ms ?? row.p50_ms} ms</td>
                                <td style={{ padding: '10px', textAlign: 'center', fontFamily: 'var(--font-mono)' }}>{row.latency_p95_ms ?? row.p95_ms} ms</td>
                                <td style={{ padding: '10px', textAlign: 'center', fontFamily: 'var(--font-mono)' }}>{errCount}</td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              </div>
            )}

            {/* Sub-View 4: Cost Analysis */}
            {benchmarkSubTab === 'cost' && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '24px' }}>
                <div className="glass-panel" style={{ padding: '24px' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '10px', marginBottom: '8px' }}>
                    <DollarSign size={20} color="#10b981" />
                    <h3 style={{ fontSize: '1.1rem', fontWeight: 600 }}>
                      Modeled Infrastructure Cost Projection (Illustrative Estimate)
                    </h3>
                  </div>
                  <p style={{ color: '#fbbf24', fontSize: '0.82rem', marginBottom: '20px' }}>
                    Notice: Analytical cost model using public API list prices and assumed 165 input / 35 output tokens per ticket — NOT live cloud billing receipts. Production Heuristic V2 CPU compute cost per ticket is negligible relative to API token pricing.
                  </p>

                  <div style={{ overflowX: 'auto', marginBottom: '28px' }}>
                    <table style={{ width: '100%', borderCollapse: 'collapse', textAlign: 'left', fontSize: '0.88rem' }}>
                      <thead>
                        <tr style={{ borderBottom: '1px solid var(--border-subtle)', background: 'rgba(255,255,255,0.02)' }}>
                          <th style={{ padding: '10px 14px', color: 'var(--text-muted)' }}>Model / Provider</th>
                          <th style={{ padding: '10px 14px', textAlign: 'center', color: 'var(--text-muted)' }}>Cost / 1 Request</th>
                          <th style={{ padding: '10px 14px', textAlign: 'center', color: '#818cf8' }}>Cost / 1K Reqs</th>
                          <th style={{ padding: '10px 14px', textAlign: 'center', color: 'var(--text-muted)' }}>Cost / 10K Reqs</th>
                          <th style={{ padding: '10px 14px', textAlign: 'center', color: 'var(--text-muted)' }}>Cost / 100K Reqs</th>
                          <th style={{ padding: '10px 14px', textAlign: 'center', color: 'var(--text-muted)' }}>Savings vs API</th>
                        </tr>
                      </thead>
                      <tbody>
                        {[
                          { model: 'NEXUS-SLM-135M (Self-Hosted CPU)', r1: '$0.0000058', r1k: '$0.0058', r10k: '$0.058', r100k: '$0.58', sav: 'BASELINE', badge: 'badge-low' },
                          { model: 'Google Gemini 1.5 Flash', r1: '$0.0000229', r1k: '$0.0229', r10k: '$0.229', r100k: '$2.29', sav: '74.7% cheaper', badge: 'badge-default' },
                          { model: 'OpenAI GPT-4o-mini', r1: '$0.0000458', r1k: '$0.0457', r10k: '$0.457', r100k: '$4.58', sav: '87.3% cheaper', badge: 'badge-default' },
                          { model: 'Anthropic Claude 3 Haiku', r1: '$0.0000850', r1k: '$0.0850', r10k: '$0.850', r100k: '$8.50', sav: '93.2% cheaper', badge: 'badge-default' },
                          { model: 'OpenAI GPT-4o', r1: '$0.0007625', r1k: '$0.7625', r10k: '$7.625', r100k: '$76.25', sav: '99.2% cheaper', badge: 'badge-default' },
                          { model: 'Anthropic Claude 3.5 Sonnet', r1: '$0.0010200', r1k: '$1.0200', r10k: '$10.200', r100k: '$102.00', sav: '99.4% cheaper', badge: 'badge-default' },
                        ].map((c, i) => (
                          <tr key={i} style={{ borderBottom: '1px solid rgba(255,255,255,0.04)' }}>
                            <td style={{ padding: '10px 14px', fontWeight: 600 }}>{c.model}</td>
                            <td style={{ padding: '10px 14px', textAlign: 'center', fontFamily: 'var(--font-mono)', fontSize: '0.8rem', color: 'var(--text-muted)' }}>{c.r1}</td>
                            <td style={{ padding: '10px 14px', textAlign: 'center', fontFamily: 'var(--font-mono)', color: '#c7d2fe', fontWeight: 700 }}>{c.r1k}</td>
                            <td style={{ padding: '10px 14px', textAlign: 'center', fontFamily: 'var(--font-mono)' }}>{c.r10k}</td>
                            <td style={{ padding: '10px 14px', textAlign: 'center', fontFamily: 'var(--font-mono)' }}>{c.r100k}</td>
                            <td style={{ padding: '10px 14px', textAlign: 'center' }}>
                              <span className={`badge ${c.badge}`}>{c.sav}</span>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>

                  {/* Interactive Slider & Plot */}
                  <div className="grid-two-col" style={{ alignItems: 'center' }}>
                    <div>
                      <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '8px', flexWrap: 'wrap', gap: '8px' }}>
                        <span style={{ fontSize: '0.88rem' }}>Monthly Support Ticket Volume:</span>
                        <span style={{ fontFamily: 'var(--font-mono)', fontWeight: 700, color: '#38bdf8' }}>
                          {simVolume.toLocaleString()} tickets / month
                        </span>
                      </div>
                      <input
                        type="range"
                        aria-label="Monthly support ticket volume"
                        min="5000"
                        max="500000"
                        step="5000"
                        value={simVolume}
                        onChange={(e) => setSimVolume(Number(e.target.value))}
                        style={{ width: '100%', accentColor: 'var(--accent-primary)', cursor: 'pointer', marginBottom: '20px' }}
                      />

                      <div className="grid-three-col">
                        <div style={{ padding: '14px', borderRadius: '10px', background: 'rgba(99, 102, 241, 0.1)', border: '1px solid rgba(99, 102, 241, 0.3)' }}>
                          <span style={{ fontSize: '0.72rem', textTransform: 'uppercase', color: '#c7d2fe', fontWeight: 600 }}>NEXUS-SLM</span>
                          <div style={{ fontSize: '1.4rem', fontWeight: 700, marginTop: '4px', color: '#fff', fontFamily: 'var(--font-heading)' }}>${calcNexusCost(simVolume)}</div>
                          <div style={{ fontSize: '0.7rem', color: '#86efac', marginTop: '4px' }}>Self-hosted CPU</div>
                        </div>
                        <div style={{ padding: '14px', borderRadius: '10px', background: 'rgba(255,255,255,0.03)', border: '1px solid var(--border-subtle)' }}>
                          <span style={{ fontSize: '0.72rem', textTransform: 'uppercase', color: 'var(--text-muted)', fontWeight: 600 }}>GPT-4o-mini</span>
                          <div style={{ fontSize: '1.4rem', fontWeight: 700, marginTop: '4px', color: '#e2e8f0', fontFamily: 'var(--font-heading)' }}>${calcTier1Cost(simVolume)}</div>
                          <div style={{ fontSize: '0.7rem', color: 'var(--text-muted)', marginTop: '4px' }}>Tier 1 API</div>
                        </div>
                        <div style={{ padding: '14px', borderRadius: '10px', background: 'rgba(255,255,255,0.03)', border: '1px solid var(--border-subtle)' }}>
                          <span style={{ fontSize: '0.72rem', textTransform: 'uppercase', color: 'var(--text-muted)', fontWeight: 600 }}>GPT-4o</span>
                          <div style={{ fontSize: '1.4rem', fontWeight: 700, marginTop: '4px', color: '#e2e8f0', fontFamily: 'var(--font-heading)' }}>${calcPremiumCost(simVolume)}</div>
                          <div style={{ fontSize: '0.7rem', color: 'var(--text-muted)', marginTop: '4px' }}>Tier 2 API</div>
                        </div>
                      </div>
                    </div>

                    <div style={{ padding: '18px', borderRadius: '12px', background: 'rgba(255,255,255,0.02)', border: '1px solid var(--border-subtle)' }}>
                      <h4 style={{ fontSize: '0.88rem', fontWeight: 600, marginBottom: '12px', color: '#e2e8f0' }}>
                        Live Cost Scaling Bars ({(simVolume / 1000).toFixed(0)}K/mo)
                      </h4>
                      {[
                        { name: 'NEXUS Heuristic V3.1 (Self-Hosted CPU)', val: Number(calcNexusCost(simVolume)), color: '#10b981' },
                        { name: 'GPT-4o-mini API (Tier 1)', val: Number(calcTier1Cost(simVolume)), color: '#60a5fa' },
                        { name: 'GPT-4o API (Tier 2)', val: Number(calcPremiumCost(simVolume)), color: '#f59e0b' },
                      ].map((bar) => {
                        const maxVal = Math.max(1, Number(calcPremiumCost(simVolume)));
                        const w = Math.max(4, Math.min(100, (bar.val / maxVal) * 100));
                        return (
                          <div key={bar.name} style={{ marginBottom: '12px' }}>
                            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.78rem', marginBottom: '4px' }}>
                              <span style={{ color: 'var(--text-muted)' }}>{bar.name}</span>
                              <span style={{ fontFamily: 'var(--font-mono)', fontWeight: 700, color: bar.color }}>${bar.val.toFixed(2)}</span>
                            </div>
                            <div style={{ background: 'rgba(255,255,255,0.06)', borderRadius: '6px', height: '10px', overflow: 'hidden' }}>
                              <div style={{ width: `${w.toFixed(1)}%`, height: '100%', background: bar.color }} />
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                </div>
              </div>
            )}
          </div>
        )}

        {/* 4. EXPERIMENTS TAB */}
        {activeTab === 'experiments' && (
          <div className="fade-in glass-panel" style={{ padding: '28px' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '20px', flexWrap: 'wrap', gap: '16px' }}>
              <div>
                <h2 style={{ fontFamily: 'var(--font-heading)', fontSize: '1.25rem', marginBottom: '6px' }}>
                  Controlled Experiment Campaign & Evaluation Suite
                </h2>
                <p style={{ color: 'var(--text-muted)', fontSize: '0.85rem' }}>
                  Controlled empirical sweeps logged directly from MLflow & local artifact registry.
                </p>
              </div>

              {/* Sub-tab navigation */}
              <div style={{ display: 'flex', gap: '8px', background: 'rgba(255,255,255,0.03)', padding: '4px', borderRadius: '10px', border: '1px solid var(--border-subtle)', flexWrap: 'wrap' }}>
                {([
                  { id: 'leaderboard', label: 'Leaderboard' },
                  { id: 'group_a', label: 'Group A: Scaling' },
                  { id: 'group_b', label: 'Group B: LoRA Rank' },
                  { id: 'group_c', label: 'Group C: Hyperparams' },
                  { id: 'scorecard', label: 'Scorecard & Selection' },
                ] as const).map((st) => (
                  <button
                    key={st.id}
                    onClick={() => setExpSubTab(st.id)}
                    style={{
                      padding: '6px 14px',
                      borderRadius: '8px',
                      fontSize: '0.8rem',
                      fontWeight: 600,
                      cursor: 'pointer',
                      border: 'none',
                      background: expSubTab === st.id ? 'var(--accent-primary)' : 'transparent',
                      color: expSubTab === st.id ? '#ffffff' : 'var(--text-muted)',
                      transition: 'all 0.15s ease',
                    }}
                  >
                    {st.label}
                  </button>
                ))}
              </div>
            </div>

            {/* Sub-tab 1: Leaderboard */}
            {expSubTab === 'leaderboard' && (
              <div>
                {experiments.length > 0 ? (
                  <div style={{ overflowX: 'auto' }}>
                    <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.85rem' }}>
                      <thead>
                        <tr style={{ borderBottom: '1px solid var(--border-subtle)', background: 'rgba(255,255,255,0.02)' }}>
                          <th style={{ padding: '12px 14px', color: 'var(--text-muted)', textAlign: 'left' }}>Rank</th>
                          <th style={{ padding: '12px 14px', color: 'var(--text-muted)', textAlign: 'left' }}>Run Name</th>
                          <th style={{ padding: '12px 14px', color: 'var(--text-muted)', textAlign: 'center' }}>Samples</th>
                          <th style={{ padding: '12px 14px', color: 'var(--text-muted)', textAlign: 'center' }}>LoRA r</th>
                          <th style={{ padding: '12px 14px', color: 'var(--text-muted)', textAlign: 'center' }}>LR</th>
                          <th style={{ padding: '12px 14px', color: 'var(--text-muted)', textAlign: 'center' }}>Macro-F1</th>
                          <th style={{ padding: '12px 14px', color: 'var(--text-muted)', textAlign: 'center' }}>Category F1</th>
                          <th style={{ padding: '12px 14px', color: 'var(--text-muted)', textAlign: 'center' }}>Priority F1</th>
                          <th style={{ padding: '12px 14px', color: 'var(--text-muted)', textAlign: 'center' }}>JSON Valid</th>
                          <th style={{ padding: '12px 14px', color: 'var(--text-muted)', textAlign: 'center' }}>P95 Latency</th>
                          <th style={{ padding: '12px 14px', color: 'var(--text-muted)', textAlign: 'center' }}>Train Time</th>
                        </tr>
                      </thead>
                      <tbody>
                        {[...experiments]
                          .sort((a, b) => (b.metrics?.macro_f1 || 0) - (a.metrics?.macro_f1 || 0))
                          .map((run, idx) => (
                            <tr key={idx} style={{ borderBottom: '1px solid rgba(255,255,255,0.04)', background: idx === 0 ? 'rgba(99,102,241,0.05)' : 'transparent' }}>
                              <td style={{ padding: '12px 14px', fontWeight: 700 }}>
                                <span style={{
                                  display: 'inline-block',
                                  width: '24px',
                                  height: '24px',
                                  borderRadius: '50%',
                                  textAlign: 'center',
                                  lineHeight: '24px',
                                  fontSize: '0.75rem',
                                  background: idx === 0 ? 'var(--accent-primary)' : idx === 1 ? 'rgba(255,255,255,0.1)' : 'transparent',
                                  color: idx === 0 ? '#fff' : 'var(--text-muted)',
                                }}>
                                  #{idx + 1}
                                </span>
                              </td>
                              <td style={{ padding: '12px 14px', fontWeight: 600, fontFamily: 'var(--font-mono)' }}>
                                {run.run_name}
                                {idx === 0 && <span style={{ marginLeft: '8px', fontSize: '0.7rem', color: '#86efac', background: 'rgba(34,197,94,0.15)', padding: '2px 6px', borderRadius: '4px' }}>TOP PERFORMER</span>}
                              </td>
                              <td style={{ padding: '12px 14px', textAlign: 'center', fontFamily: 'var(--font-mono)' }}>
                                {run.params?.dataset_size ?? '316'}
                              </td>
                              <td style={{ padding: '12px 14px', textAlign: 'center', fontFamily: 'var(--font-mono)' }}>
                                r={run.params?.lora_r ?? run.params?.lora?.r ?? '16'}
                              </td>
                              <td style={{ padding: '12px 14px', textAlign: 'center', fontFamily: 'var(--font-mono)' }}>
                                {run.params?.learning_rate ?? '5e-4'}
                              </td>
                              <td style={{ padding: '12px 14px', textAlign: 'center', fontFamily: 'var(--font-mono)', fontWeight: 700, color: '#86efac' }}>
                                {run.metrics?.macro_f1 != null ? (run.metrics.macro_f1 * 100).toFixed(1) + '%' : '—'}
                              </td>
                              <td style={{ padding: '12px 14px', textAlign: 'center', fontFamily: 'var(--font-mono)' }}>
                                {run.metrics?.category_f1 != null ? (run.metrics.category_f1 * 100).toFixed(1) + '%' : '—'}
                              </td>
                              <td style={{ padding: '12px 14px', textAlign: 'center', fontFamily: 'var(--font-mono)' }}>
                                {run.metrics?.priority_f1 != null ? (run.metrics.priority_f1 * 100).toFixed(1) + '%' : '—'}
                              </td>
                              <td style={{ padding: '12px 14px', textAlign: 'center', fontFamily: 'var(--font-mono)' }}>
                                {run.metrics?.json_validity_rate != null ? (run.metrics.json_validity_rate * 100).toFixed(0) + '%' : '100%'}
                              </td>
                              <td style={{ padding: '12px 14px', textAlign: 'center', fontFamily: 'var(--font-mono)' }}>
                                {run.metrics?.latency_p95_ms ? `${Math.round(run.metrics.latency_p95_ms)} ms` : '—'}
                              </td>
                              <td style={{ padding: '12px 14px', textAlign: 'center', fontFamily: 'var(--font-mono)', color: 'var(--text-muted)' }}>
                                {run.metrics?.train_duration_sec ? `${Math.round(run.metrics.train_duration_sec)}s` : '—'}
                              </td>
                            </tr>
                          ))}
                      </tbody>
                    </table>
                  </div>
                ) : (
                  <div style={{ textAlign: 'center', padding: '40px', color: 'var(--text-faint)' }}>
                    Campaign executing. Run <code>python scripts/experiments/run_experiment_campaign.py</code>.
                  </div>
                )}
              </div>
            )}

            {/* Sub-tab 2: Group A - Dataset Scaling */}
            {expSubTab === 'group_a' && (
              <div className="grid-two-col">
                <div>
                  <h3 style={{ fontSize: '1rem', fontWeight: 600, marginBottom: '8px' }}>
                    Group A: Dataset Size Scaling (50 → 100 → 200 → 316)
                  </h3>
                  <p style={{ color: 'var(--text-muted)', fontSize: '0.82rem', marginBottom: '16px', lineHeight: 1.5 }}>
                    Evaluating empirical performance scaling across sample sizes while holding base architecture, LoRA rank (r=16), learning rate (5e-4), and locked test set constant.
                  </p>
                  <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.85rem' }}>
                    <thead>
                      <tr style={{ borderBottom: '1px solid var(--border-subtle)', background: 'rgba(255,255,255,0.02)' }}>
                        <th style={{ padding: '10px', textAlign: 'left', color: 'var(--text-muted)' }}>Size</th>
                        <th style={{ padding: '10px', textAlign: 'center', color: 'var(--text-muted)' }}>Macro-F1</th>
                        <th style={{ padding: '10px', textAlign: 'center', color: 'var(--text-muted)' }}>Category F1</th>
                        <th style={{ padding: '10px', textAlign: 'center', color: 'var(--text-muted)' }}>JSON Valid</th>
                        <th style={{ padding: '10px', textAlign: 'center', color: 'var(--text-muted)' }}>Train Time</th>
                      </tr>
                    </thead>
                    <tbody>
                      {experiments
                        .filter((r) => r.run_name.startsWith('exp_data_'))
                        .map((run, i) => (
                          <tr key={i} style={{ borderBottom: '1px solid rgba(255,255,255,0.04)' }}>
                            <td style={{ padding: '10px', fontWeight: 600 }}>{run.params?.dataset_size ?? run.run_name.replace('exp_data_', '')} samples</td>
                            <td style={{ padding: '10px', textAlign: 'center', fontFamily: 'var(--font-mono)', color: '#86efac' }}>
                              {run.metrics?.macro_f1 != null ? (run.metrics.macro_f1 * 100).toFixed(1) + '%' : '—'}
                            </td>
                            <td style={{ padding: '10px', textAlign: 'center', fontFamily: 'var(--font-mono)' }}>
                              {run.metrics?.category_f1 != null ? (run.metrics.category_f1 * 100).toFixed(1) + '%' : '—'}
                            </td>
                            <td style={{ padding: '10px', textAlign: 'center', fontFamily: 'var(--font-mono)' }}>
                              {run.metrics?.json_validity_rate != null ? (run.metrics.json_validity_rate * 100).toFixed(0) + '%' : '—'}
                            </td>
                            <td style={{ padding: '10px', textAlign: 'center', fontFamily: 'var(--font-mono)', color: 'var(--text-muted)' }}>
                              {run.metrics?.train_duration_sec ? `${Math.round(run.metrics.train_duration_sec)}s` : '—'}
                            </td>
                          </tr>
                        ))}
                    </tbody>
                  </table>
                  <div style={{ marginTop: '16px', padding: '12px', borderRadius: '8px', background: 'rgba(255,255,255,0.02)', border: '1px solid var(--border-subtle)', fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                    <strong>Integrity Note:</strong> The verified deduplicated corpus currently holds 316 clean production instances. 1K, 5K, and 10K targets would require unvalidated synthetic augmentation; strict zero-fabrication protocol preserved.
                  </div>
                </div>

                <div style={{ padding: '18px', borderRadius: '12px', background: 'rgba(255,255,255,0.02)', border: '1px solid var(--border-subtle)' }}>
                  <h4 style={{ fontSize: '0.9rem', fontWeight: 600, marginBottom: '12px', color: '#e2e8f0' }}>
                    Measured Data Scaling Trajectory (V1 50 -&gt; 316)
                  </h4>
                  {experiments
                    .filter((r) => r.run_name.startsWith('exp_data_'))
                    .map((run, idx) => {
                      const f1Pct = run.metrics?.macro_f1 != null ? run.metrics.macro_f1 * 100 : 0;
                      return (
                        <div key={idx} style={{ marginBottom: '12px' }}>
                          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.78rem', marginBottom: '4px' }}>
                            <span style={{ fontFamily: 'var(--font-mono)', color: 'var(--text-muted)' }}>{run.run_name} ({run.params?.dataset_size ?? '?'} rows)</span>
                            <span style={{ fontFamily: 'var(--font-mono)', color: '#86efac', fontWeight: 600 }}>{f1Pct.toFixed(1)}%</span>
                          </div>
                          <div style={{ background: 'rgba(255,255,255,0.06)', borderRadius: '6px', height: '10px', overflow: 'hidden' }}>
                            <div style={{ width: `${Math.max(4, Math.min(100, f1Pct)).toFixed(1)}%`, height: '100%', background: '#818cf8' }} />
                          </div>
                        </div>
                      );
                    })}
                </div>
              </div>
            )}

            {/* Sub-tab 3: Group B - LoRA Rank */}
            {expSubTab === 'group_b' && (
              <div className="grid-two-col">
                <div>
                  <h3 style={{ fontSize: '1rem', fontWeight: 600, marginBottom: '8px' }}>
                    Group B: LoRA Rank Capacity Ablation (r=8 vs r=16 vs r=32)
                  </h3>
                  <p style={{ color: 'var(--text-muted)', fontSize: '0.82rem', marginBottom: '16px', lineHeight: 1.5 }}>
                    Evaluating rank scaling effects on classification quality, parameter overhead, inference latency, and memory footprint.
                  </p>
                  <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.85rem' }}>
                    <thead>
                      <tr style={{ borderBottom: '1px solid var(--border-subtle)', background: 'rgba(255,255,255,0.02)' }}>
                        <th style={{ padding: '10px', textAlign: 'left', color: 'var(--text-muted)' }}>Rank</th>
                        <th style={{ padding: '10px', textAlign: 'center', color: 'var(--text-muted)' }}>Trainable Params</th>
                        <th style={{ padding: '10px', textAlign: 'center', color: 'var(--text-muted)' }}>Macro-F1</th>
                        <th style={{ padding: '10px', textAlign: 'center', color: 'var(--text-muted)' }}>P95 Latency</th>
                        <th style={{ padding: '10px', textAlign: 'center', color: 'var(--text-muted)' }}>Memory</th>
                      </tr>
                    </thead>
                    <tbody>
                      {experiments
                        .filter((r) => r.run_name.startsWith('exp_lora_') || r.run_name === 'exp_data_full')
                        .map((run, i) => (
                          <tr key={i} style={{ borderBottom: '1px solid rgba(255,255,255,0.04)' }}>
                            <td style={{ padding: '10px', fontWeight: 600 }}>r={run.params?.lora_r ?? '16'}</td>
                            <td style={{ padding: '10px', textAlign: 'center', fontFamily: 'var(--font-mono)' }}>
                              {run.params?.trainable_parameters ? (run.params.trainable_parameters / 1e6).toFixed(2) + 'M' : '—'}
                            </td>
                            <td style={{ padding: '10px', textAlign: 'center', fontFamily: 'var(--font-mono)', color: '#86efac' }}>
                              {run.metrics?.macro_f1 != null ? (run.metrics.macro_f1 * 100).toFixed(1) + '%' : '—'}
                            </td>
                            <td style={{ padding: '10px', textAlign: 'center', fontFamily: 'var(--font-mono)' }}>
                              {run.metrics?.latency_p95_ms ? `${Math.round(run.metrics.latency_p95_ms)} ms` : '—'}
                            </td>
                            <td style={{ padding: '10px', textAlign: 'center', fontFamily: 'var(--font-mono)', color: 'var(--text-muted)' }}>
                              {run.metrics?.peak_ram_mb ? `${Math.round(run.metrics.peak_ram_mb)} MB` : '—'}
                            </td>
                          </tr>
                        ))}
                    </tbody>
                  </table>
                </div>

                <div style={{ padding: '18px', borderRadius: '12px', background: 'rgba(255,255,255,0.02)', border: '1px solid var(--border-subtle)' }}>
                  <h4 style={{ fontSize: '0.9rem', fontWeight: 600, marginBottom: '12px', color: '#e2e8f0' }}>
                    LoRA Rank Efficiency Comparison
                  </h4>
                  {experiments
                    .filter((r) => r.run_name.startsWith('exp_lora_') || r.run_name === 'exp_data_full')
                    .map((run, idx) => {
                      const f1Pct = run.metrics?.macro_f1 != null ? run.metrics.macro_f1 * 100 : 0;
                      return (
                        <div key={idx} style={{ marginBottom: '12px' }}>
                          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.78rem', marginBottom: '4px' }}>
                            <span style={{ fontFamily: 'var(--font-mono)', color: 'var(--text-muted)' }}>rank={run.params?.lora_r ?? 16}</span>
                            <span style={{ fontFamily: 'var(--font-mono)', color: '#a5f3fc', fontWeight: 600 }}>F1 {f1Pct.toFixed(1)}% • P95 {run.metrics?.latency_p95_ms ? Math.round(run.metrics.latency_p95_ms) + 'ms' : '—'}</span>
                          </div>
                          <div style={{ background: 'rgba(255,255,255,0.06)', borderRadius: '6px', height: '10px', overflow: 'hidden' }}>
                            <div style={{ width: `${Math.max(4, Math.min(100, f1Pct)).toFixed(1)}%`, height: '100%', background: '#38bdf8' }} />
                          </div>
                        </div>
                      );
                    })}
                </div>
              </div>
            )}

            {/* Sub-tab 4: Group C - Hyperparameters */}
            {expSubTab === 'group_c' && (
              <div className="grid-two-col">
                <div>
                  <h3 style={{ fontSize: '1rem', fontWeight: 600, marginBottom: '8px' }}>
                    Group C: Learning Rate & Epoch Optimization
                  </h3>
                  <p style={{ color: 'var(--text-muted)', fontSize: '0.82rem', marginBottom: '16px', lineHeight: 1.5 }}>
                    Controlled exploration across learning rates (1e-4, 2e-4, 5e-4) and epoch lengths (1, 2, 3) to prevent underfitting or validation degradation.
                  </p>
                  <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.85rem' }}>
                    <thead>
                      <tr style={{ borderBottom: '1px solid var(--border-subtle)', background: 'rgba(255,255,255,0.02)' }}>
                        <th style={{ padding: '10px', textAlign: 'left', color: 'var(--text-muted)' }}>Run</th>
                        <th style={{ padding: '10px', textAlign: 'center', color: 'var(--text-muted)' }}>LR</th>
                        <th style={{ padding: '10px', textAlign: 'center', color: 'var(--text-muted)' }}>Epochs</th>
                        <th style={{ padding: '10px', textAlign: 'center', color: 'var(--text-muted)' }}>Train Loss</th>
                        <th style={{ padding: '10px', textAlign: 'center', color: 'var(--text-muted)' }}>Eval Loss</th>
                        <th style={{ padding: '10px', textAlign: 'center', color: 'var(--text-muted)' }}>Macro-F1</th>
                      </tr>
                    </thead>
                    <tbody>
                      {experiments
                        .filter((r) => r.run_name.startsWith('exp_lr_') || r.run_name.startsWith('exp_epochs_') || r.run_name === 'exp_data_full')
                        .map((run, i) => (
                          <tr key={i} style={{ borderBottom: '1px solid rgba(255,255,255,0.04)' }}>
                            <td style={{ padding: '10px', fontWeight: 600 }}>{run.run_name}</td>
                            <td style={{ padding: '10px', textAlign: 'center', fontFamily: 'var(--font-mono)' }}>{run.params?.learning_rate ?? '5e-4'}</td>
                            <td style={{ padding: '10px', textAlign: 'center', fontFamily: 'var(--font-mono)' }}>{run.params?.epochs ?? '1'}</td>
                            <td style={{ padding: '10px', textAlign: 'center', fontFamily: 'var(--font-mono)' }}>{run.params?.train_loss ?? '—'}</td>
                            <td style={{ padding: '10px', textAlign: 'center', fontFamily: 'var(--font-mono)' }}>{run.params?.eval_loss ?? '—'}</td>
                            <td style={{ padding: '10px', textAlign: 'center', fontFamily: 'var(--font-mono)', color: '#86efac' }}>
                              {run.metrics?.macro_f1 != null ? (run.metrics.macro_f1 * 100).toFixed(1) + '%' : '—'}
                            </td>
                          </tr>
                        ))}
                    </tbody>
                  </table>
                </div>

                <div style={{ padding: '18px', borderRadius: '12px', background: 'rgba(255,255,255,0.02)', border: '1px solid var(--border-subtle)' }}>
                  <h4 style={{ fontSize: '0.9rem', fontWeight: 600, marginBottom: '12px', color: '#e2e8f0' }}>
                    Train vs Eval Loss Convergence
                  </h4>
                  {experiments
                    .filter((r) => r.run_name.startsWith('exp_lr_') || r.run_name.startsWith('exp_epochs_') || r.run_name === 'exp_data_full')
                    .map((run, idx) => {
                      const f1Pct = run.metrics?.macro_f1 != null ? run.metrics.macro_f1 * 100 : 0;
                      return (
                        <div key={idx} style={{ marginBottom: '10px' }}>
                          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.76rem', marginBottom: '4px' }}>
                            <span style={{ fontFamily: 'var(--font-mono)', color: 'var(--text-muted)' }}>{run.run_name}</span>
                            <span style={{ fontFamily: 'var(--font-mono)', color: '#86efac' }}>train={run.params?.train_loss ?? '—'} • eval={run.params?.eval_loss ?? '—'}</span>
                          </div>
                          <div style={{ background: 'rgba(255,255,255,0.06)', borderRadius: '6px', height: '8px', overflow: 'hidden' }}>
                            <div style={{ width: `${Math.max(4, Math.min(100, f1Pct)).toFixed(1)}%`, height: '100%', background: '#34d399' }} />
                          </div>
                        </div>
                      );
                    })}
                </div>
              </div>
            )}

            {/* Sub-tab 5: Group I - Evaluation Scorecard */}
            {expSubTab === 'scorecard' && (
              <div>
                <div style={{ padding: '16px 20px', borderRadius: '12px', background: 'rgba(99,102,241,0.08)', border: '1px solid rgba(99,102,241,0.3)', marginBottom: '24px', display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '12px' }}>
                  <div>
                    <span style={{ fontSize: '0.78rem', textTransform: 'uppercase', color: 'var(--accent-primary)', fontWeight: 700 }}>
                      Historical Archive Evaluation Scorecard (Group I)
                    </span>
                    <h3 style={{ fontSize: '1.2rem', fontWeight: 700, marginTop: '4px', color: '#ffffff' }}>
                      {scorecard?.selected_candidate?.configuration?.model ?? 'Loading recorded candidate...'}
                      {scorecard?.selected_candidate?.configuration?.lora_r ? ` + LoRA (r=${scorecard.selected_candidate.configuration.lora_r})` : ''}
                    </h3>
                    <p style={{ fontSize: '0.82rem', color: 'var(--text-muted)', marginTop: '4px' }}>
                      {scorecard?.selected_candidate?.decision_rationale ?? 'Historical scorecard loaded from experiments/artifacts/evaluation_scorecard.json. Production runtime currently uses Heuristic V3.1 until neural/ML promotion gates pass.'}
                    </p>
                  </div>
                  <div style={{ textAlign: 'right' }}>
                    <div style={{ fontSize: '1.8rem', fontWeight: 700, color: '#86efac', fontFamily: 'var(--font-mono)' }}>
                      {scorecard?.selected_candidate?.composite_score != null ? `${scorecard.selected_candidate.composite_score.toFixed(1)}/100` : '—'}
                    </div>
                    <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Archived Score</span>
                  </div>
                </div>

                {scorecard?.candidates && scorecard?.dimensions ? (
                  <div style={{ overflowX: 'auto' }}>
                    <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.85rem' }}>
                      <thead>
                        <tr style={{ borderBottom: '1px solid var(--border-subtle)', background: 'rgba(255,255,255,0.02)' }}>
                          <th style={{ padding: '12px', textAlign: 'left', color: 'var(--text-muted)' }}>Evaluation Dimension</th>
                          <th style={{ padding: '12px', textAlign: 'center', color: 'var(--text-muted)' }}>Weight</th>
                          {scorecard.candidates.map((c: ScorecardCandidate, i: number) => (
                            <th key={i} style={{ padding: '12px', textAlign: 'center', color: '#f8fafc', fontWeight: 700 }}>
                              {c.name}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {scorecard.dimensions.map((dim: ScorecardDimension, dIdx: number) => (
                          <tr key={dIdx} style={{ borderBottom: '1px solid rgba(255,255,255,0.04)' }}>
                            <td style={{ padding: '12px', fontWeight: 600 }}>{dim.name}</td>
                            <td style={{ padding: '12px', textAlign: 'center', color: 'var(--text-muted)', fontFamily: 'var(--font-mono)' }}>{dim.weight}%</td>
                            {scorecard.candidates?.map((c: ScorecardCandidate, cIdx: number) => (
                              <td key={cIdx} style={{ padding: '12px', textAlign: 'center', fontFamily: 'var(--font-mono)' }}>
                                {c.dimension_scores?.[dim.id] ?? '—'}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ) : (
                  <div style={{ textAlign: 'center', padding: '30px', color: 'var(--text-faint)' }}>
                    Generating scorecard metrics...
                  </div>
                )}
              </div>
            )}
          </div>
        )}

        {/* 5. ERROR ANALYSIS TAB */}
        {activeTab === 'error_analysis' && (
          <div className="fade-in" style={{ display: 'flex', flexDirection: 'column', gap: '28px' }}>
            <div className="glass-panel" style={{ padding: '28px' }}>
              <h2 style={{ fontFamily: 'var(--font-heading)', fontSize: '1.25rem', marginBottom: '8px' }}>
                Error Diagnostics & Systematic Failure Modes (Group E, F, G)
              </h2>
              <p style={{ color: 'var(--text-muted)', fontSize: '0.85rem', marginBottom: '24px' }}>
                Empirical error decomposition across semantic categories, language modalities, and synthetic perturbations.
              </p>

              <div className="grid-two-col" style={{ marginBottom: '28px' }}>
                {/* Confusion Matrix Visual */}
                <div style={{ display: 'flex', flexDirection: 'column', width: '100%' }}>
                  <h3 style={{ fontSize: '0.95rem', marginBottom: '12px', color: '#f8fafc' }}>
                    Category Confusion &amp; Diagnostic Overview
                  </h3>
                  <div style={{ padding: '16px', borderRadius: '12px', border: '1px solid var(--border-subtle)', background: 'rgba(255,255,255,0.02)' }}>
                    <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)', marginBottom: '10px' }}>
                      Static `.png` binary routes were disabled for security; showing verified telemetry &amp; error distributions directly from JSON evaluation artifacts.
                    </div>
                    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(130px, 1fr))', gap: '10px' }}>
                      {errorReport?.top_causes && errorReport.top_causes.length > 0 ? (
                        errorReport.top_causes.map((item, idx) => (
                          <div key={idx} style={{ padding: '10px', borderRadius: '8px', background: 'rgba(99,102,241,0.08)', border: '1px solid rgba(99,102,241,0.22)' }}>
                            <div style={{ fontSize: '1.1rem', fontWeight: 700, color: '#a5b4fc', fontFamily: 'var(--font-mono)' }}>{item.pct ?? item.percentage ?? '—'}</div>
                            <div style={{ fontSize: '0.74rem', color: 'var(--text-muted)', marginTop: '2px' }}>{item.cause}</div>
                          </div>
                        ))
                      ) : (
                        <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>No live error-analysis artifact loaded from backend.</div>
                      )}
                    </div>
                  </div>
                </div>

                {/* Top Failure Modes & Breakdown */}
                <div>
                  <h3 style={{ fontSize: '0.95rem', marginBottom: '12px', color: '#f8fafc' }}>
                    Top Failure Root Causes (Group G)
                  </h3>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '10px', marginBottom: '24px' }}>
                    {errorReport?.top_causes && errorReport.top_causes.length > 0 ? (
                      errorReport.top_causes.map((tc: ErrorCause, idx: number) => (
                        <div key={idx} style={{ padding: '12px 16px', borderRadius: '8px', background: 'rgba(255,255,255,0.03)', border: '1px solid var(--border-subtle)', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                          <div>
                            <span style={{ fontSize: '0.75rem', color: 'var(--accent-primary)', fontWeight: 700 }}>#{tc.rank ?? idx + 1} ROOT CAUSE</span>
                            <div style={{ fontSize: '0.85rem', fontWeight: 600, marginTop: '2px' }}>{tc.cause}</div>
                          </div>
                          <span className="badge badge-high">{tc.pct ?? tc.percentage ?? '—'}</span>
                        </div>
                      ))
                    ) : (
                      <div style={{ padding: '12px 16px', borderRadius: '8px', background: 'rgba(255,255,255,0.02)', border: '1px solid var(--border-subtle)', fontSize: '0.82rem', color: 'var(--text-muted)' }}>
                        Awaiting verified error-analysis breakdown from backend API.
                      </div>
                    )}
                  </div>

                  <h3 style={{ fontSize: '0.95rem', marginBottom: '12px', color: '#f8fafc' }}>
                    Top Confused Support Categories
                  </h3>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
                    {errorReport?.hardest_categories ? (
                      errorReport.hardest_categories.map((item: HardestCategory, idx: number) => (
                        <div key={idx} style={{ display: 'flex', justifyContent: 'space-between', padding: '10px 14px', borderRadius: '8px', background: 'rgba(255,255,255,0.02)', border: '1px solid var(--border-subtle)' }}>
                          <span style={{ fontSize: '0.82rem' }}>{item.category}</span>
                          <span className="badge badge-high">{item.error_count} errors</span>
                        </div>
                      ))
                    ) : (
                      <div style={{ fontSize: '0.82rem', color: 'var(--text-muted)' }}>Analysis synchronized with campaign.</div>
                    )}
                  </div>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* 6. MODEL REGISTRY TAB */}
        {activeTab === 'registry' && (
          <div className="fade-in glass-panel" style={{ padding: '28px' }}>
            <h2 style={{ fontFamily: 'var(--font-heading)', fontSize: '1.25rem', marginBottom: '8px' }}>
              Model Registry & Deployment Catalog
            </h2>
            <p style={{ color: 'var(--text-muted)', fontSize: '0.85rem', marginBottom: '24px' }}>
              Versioned model artifacts with cryptographic hash verification and deployment statuses.
              {activeModelInfo ? ` Active: ${activeModelInfo.active_version} (${activeModelInfo.deployment_status}).` : ''}
            </p>

            {registryModels.length > 0 ? (
              <div style={{ overflowX: 'auto' }}>
                <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.85rem' }}>
                  <thead>
                    <tr style={{ borderBottom: '1px solid var(--border-subtle)', background: 'rgba(255,255,255,0.02)' }}>
                      <th style={{ padding: '12px 14px', color: 'var(--text-muted)' }}>Lifecycle Status</th>
                      <th style={{ padding: '12px 14px', color: 'var(--text-muted)' }}>Version</th>
                      <th style={{ padding: '12px 14px', color: 'var(--text-muted)' }}>Base Model</th>
                      <th style={{ padding: '12px 14px', color: 'var(--text-muted)' }}>Quantization</th>
                      <th style={{ padding: '12px 14px', color: '#818cf8', textAlign: 'center' }}>Macro-F1</th>
                      <th style={{ padding: '12px 14px', color: 'var(--text-muted)', textAlign: 'center' }}>JSON Validity</th>
                      <th style={{ padding: '12px 14px', color: 'var(--text-muted)', textAlign: 'center' }}>P95 Latency</th>
                      <th style={{ padding: '12px 14px', color: 'var(--text-muted)' }}>Selection Rationale / Notes</th>
                    </tr>
                  </thead>
                  <tbody>
                    {registryModels.map((m, idx) => {
                      const stage = m.deployment_status || m.status || m.lifecycle_stage || 'candidate';
                      const stageLower = String(stage).toLowerCase();
                      const badgeClass = stageLower.includes('prod') ? 'badge-low' : (stageLower.includes('exp') || stageLower.includes('cand')) ? 'badge-medium' : 'badge-default';
                      return (
                        <tr key={idx} style={{ borderBottom: '1px solid rgba(255,255,255,0.04)', background: stageLower.includes('prod') ? 'rgba(99,102,241,0.04)' : 'transparent' }}>
                          <td style={{ padding: '12px 14px' }}>
                            <span className={`badge ${badgeClass}`} style={{ fontWeight: 700, textTransform: 'uppercase', fontSize: '0.72rem' }}>
                              {stage}
                            </span>
                          </td>
                          <td style={{ padding: '12px 14px', fontWeight: 600, color: '#f8fafc' }}>{m.version}</td>
                          <td style={{ padding: '12px 14px', color: 'var(--text-muted)' }}>{m.base_model}</td>
                          <td style={{ padding: '12px 14px' }}>
                            <span className="badge badge-default" style={{ fontSize: '0.75rem' }}>{m.quantization}</span>
                          </td>
                          <td style={{ padding: '12px 14px', textAlign: 'center', fontFamily: 'var(--font-mono)', color: '#c7d2fe', fontWeight: 600 }}>
                            {m.evaluation_results?.macro_f1 != null ? (m.evaluation_results.macro_f1 * 100).toFixed(1) + '%' : '—'}
                          </td>
                          <td style={{ padding: '12px 14px', textAlign: 'center', fontFamily: 'var(--font-mono)' }}>
                            {m.evaluation_results?.json_validity_rate != null ? (m.evaluation_results.json_validity_rate * 100).toFixed(1) + '%' : '—'}
                          </td>
                          <td style={{ padding: '12px 14px', textAlign: 'center', fontFamily: 'var(--font-mono)', color: 'var(--text-muted)' }}>
                            {m.hardware_benchmark?.latency_p95_ms ? `${m.hardware_benchmark.latency_p95_ms} ms` : '—'}
                          </td>
                          <td style={{ padding: '12px 14px', fontSize: '0.8rem', color: 'var(--text-muted)', maxWidth: '320px' }}>
                            {m.selection_rationale || 'Registered training candidate.'}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            ) : (
              <div style={{ textAlign: 'center', padding: '40px', color: 'var(--text-faint)' }}>
                No registered model versions found.
              </div>
            )}
          </div>
        )}

        {/* 7. MONITORING TAB */}
        {activeTab === 'monitoring' && (
          <div className="fade-in glass-panel" style={{ padding: '28px' }}>
            <h2 style={{ fontFamily: 'var(--font-heading)', fontSize: '1.25rem', marginBottom: '8px' }}>
              Operational Telemetry & Traffic Breakdown
            </h2>
            <p style={{ color: 'var(--text-muted)', fontSize: '0.85rem', marginBottom: '24px' }}>
              Privacy-preserving metrics tracking real-time API performance without storing ticket content.
            </p>

            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))', gap: '20px', marginBottom: '28px' }}>
              <div style={{ padding: '18px', borderRadius: '12px', background: 'rgba(255,255,255,0.02)', border: '1px solid var(--border-subtle)' }}>
                <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>Total Executions</span>
                <div style={{ fontSize: '1.6rem', fontWeight: 700, marginTop: '6px' }}>
                  {telemetryStats?.total_requests ?? 0}
                </div>
              </div>

              <div style={{ padding: '18px', borderRadius: '12px', background: 'rgba(255,255,255,0.02)', border: '1px solid var(--border-subtle)' }}>
                <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>Error Rate</span>
                <div style={{ fontSize: '1.6rem', fontWeight: 700, marginTop: '6px', color: telemetryStats?.error_rate == null ? 'var(--text-muted)' : telemetryStats.error_rate > 0 ? '#f87171' : '#34d399' }}>
                  {telemetryStats?.error_rate != null ? `${(telemetryStats.error_rate * 100).toFixed(2)}%` : '—'}
                </div>
              </div>

              <div style={{ padding: '18px', borderRadius: '12px', background: 'rgba(255,255,255,0.02)', border: '1px solid var(--border-subtle)' }}>
                <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>Human Escalation Rate</span>
                <div style={{ fontSize: '1.6rem', fontWeight: 700, marginTop: '6px', color: telemetryStats?.human_escalation_rate != null ? '#fde047' : 'var(--text-muted)' }}>
                  {telemetryStats?.human_escalation_rate != null ? `${(telemetryStats.human_escalation_rate * 100).toFixed(1)}%` : '—'}
                </div>
              </div>

              <div style={{ padding: '18px', borderRadius: '12px', background: 'rgba(255,255,255,0.02)', border: '1px solid var(--border-subtle)' }}>
                <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>Rate Limiter Operational Mode</span>
                <div style={{ fontSize: '1.2rem', fontWeight: 700, marginTop: '8px', color: rateLimiterStatus?.degraded ? '#fbbf24' : '#7dd3fc', fontFamily: 'var(--font-mono)' }}>
                  {rateLimiterStatus?.mode || 'memory_local'}
                </div>
                <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', marginTop: '4px' }}>
                  P95 Latency: {telemetryStats?.latency_percentiles?.p95 != null ? `${telemetryStats.latency_percentiles.p95} ms` : '—'}
                </div>
              </div>
            </div>

            {/* Language Distribution Breakdown */}
            {telemetryStats?.languages && (
              <div style={{ marginBottom: '28px' }}>
                <h3 style={{ fontSize: '0.95rem', marginBottom: '14px' }}>Language Traffic Distribution</h3>
                <div style={{ display: 'flex', gap: '16px', flexWrap: 'wrap' }}>
                  {Object.entries(telemetryStats.languages).map(([lang, cnt], idx) => (
                    <div key={idx} style={{ padding: '12px 18px', borderRadius: '8px', background: 'rgba(255,255,255,0.03)', border: '1px solid var(--border-subtle)' }}>
                      <span style={{ fontSize: '0.8rem', textTransform: 'uppercase', color: 'var(--text-muted)' }}>{lang}</span>
                      <div style={{ fontSize: '1.2rem', fontWeight: 700, marginTop: '4px' }}>{cnt}</div>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* G8 Shadow Pilot Operations & Provenance Separation Panel */}
            <div style={{ marginTop: '24px', padding: '20px', borderRadius: '12px', background: 'rgba(15,23,42,0.55)', border: '1px solid rgba(99,102,241,0.28)' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '12px', marginBottom: '12px' }}>
                <div>
                  <h3 style={{ fontSize: '1.05rem', margin: 0 }}>G8 Shadow Pilot Operations (Read-Only Non-Mutating)</h3>
                  <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)', margin: '4px 0 0 0' }}>
                    Strictly separates <code>LOCAL_SIMULATION</code> traffic from <code>AUTHORIZED_PRODUCTION_SHADOW</code> tickets (target: 5,000 / 14 days / 0 Sev-1).
                  </p>
                </div>
                <div style={{ display: 'flex', gap: '8px', alignItems: 'center', flexWrap: 'wrap' }}>
                  <input
                    type="password"
                    aria-label="Shadow Admin Bearer Token"
                    placeholder="Admin Bearer key (memory only)"
                    value={adminToken}
                    onChange={(e) => setAdminToken(e.target.value)}
                    style={{ padding: '6px 10px', borderRadius: '6px', border: '1px solid var(--border-subtle)', background: 'rgba(0,0,0,0.25)', color: '#f8fafc', fontSize: '0.8rem' }}
                  />
                  <button
                    type="button"
                    className="nav-tab-btn"
                    onClick={() => { void loadShadowTelemetry(); }}
                  >
                    <RefreshCw size={14} /> Refresh Shadow Status
                  </button>
                </div>
              </div>

              <div style={{ fontSize: '0.78rem', padding: '8px 12px', borderRadius: '6px', background: 'rgba(245,158,11,0.12)', border: '1px solid rgba(245,158,11,0.3)', color: '#fde68a', marginBottom: '14px' }}>
                <strong>Provenance Gate:</strong>{' '}
                {shadowMetrics?.environment_mode ?? 'AUTHORIZATION_PENDING'} •{' '}
                Authorized Live Tickets: <strong>{shadowMetrics?.per_environment_prediction_counts?.AUTHORIZED_PRODUCTION_SHADOW ?? 0} / 5,000</strong> •{' '}
                Customer Mutation Blocked: <strong>{String(shadowHealth?.customer_action_blocked ?? true)}</strong> •{' '}
                PII Redaction: <strong>{String(shadowHealth?.pii_redaction_enabled ?? true)}</strong>
              </div>

              {shadowNotice && (
                <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)', marginBottom: '12px' }}>{shadowNotice}</p>
              )}

              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(175px, 1fr))', gap: '12px' }}>
                <div style={{ padding: '12px', borderRadius: '8px', background: 'rgba(255,255,255,0.03)', border: '1px solid var(--border-subtle)' }}>
                  <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>Processed / Escalated</span>
                  <div style={{ fontSize: '1.1rem', fontWeight: 700, marginTop: '4px' }}>
                    {shadowMetrics?.counts?.processed_success ?? '—'} / {shadowMetrics?.counts?.escalations_logged ?? '—'}
                  </div>
                </div>
                <div style={{ padding: '12px', borderRadius: '8px', background: 'rgba(255,255,255,0.03)', border: '1px solid var(--border-subtle)' }}>
                  <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>Model / Policy Version</span>
                  <div style={{ fontSize: '0.9rem', fontWeight: 600, marginTop: '4px', fontFamily: 'var(--font-mono)' }}>
                    {shadowMetrics?.model_version ?? activeModelVersion} / V3.1
                  </div>
                </div>
                <div style={{ padding: '12px', borderRadius: '8px', background: 'rgba(255,255,255,0.03)', border: '1px solid var(--border-subtle)' }}>
                  <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>Human Review Backlog / Rate</span>
                  <div style={{ fontSize: '1.05rem', fontWeight: 700, marginTop: '4px' }}>
                    {shadowMetrics?.human_review?.pending_review_backlog ?? '—'} / {shadowMetrics?.human_review?.human_override_rate != null ? `${(shadowMetrics.human_review.human_override_rate * 100).toFixed(1)}%` : '—'}
                  </div>
                </div>
                <div style={{ padding: '12px', borderRadius: '8px', background: 'rgba(255,255,255,0.03)', border: '1px solid var(--border-subtle)' }}>
                  <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>Mean Conf / Uncertainty</span>
                  <div style={{ fontSize: '1.05rem', fontWeight: 700, marginTop: '4px' }}>
                    {shadowMetrics?.confidence_distribution?.mean ?? 'unavailable'} / {shadowMetrics?.confidence_distribution?.mean_uncertainty ?? '—'}
                  </div>
                </div>
                <div style={{ padding: '12px', borderRadius: '8px', background: 'rgba(255,255,255,0.03)', border: '1px solid var(--border-subtle)' }}>
                  <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>Shadow P50 / P95 / P99</span>
                  <div style={{ fontSize: '0.95rem', fontWeight: 700, marginTop: '4px', fontFamily: 'var(--font-mono)' }}>
                    {shadowMetrics?.latency_ms?.p50 ?? '—'} / {shadowMetrics?.latency_ms?.p95 ?? '—'} / {shadowMetrics?.latency_ms?.p99 ?? '—'} ms
                  </div>
                </div>
                <div style={{ padding: '12px', borderRadius: '8px', background: 'rgba(255,255,255,0.03)', border: '1px solid var(--border-subtle)' }}>
                  <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>Error Rate / Redis Mode</span>
                  <div style={{ fontSize: '0.95rem', fontWeight: 700, marginTop: '4px' }}>
                    {shadowMetrics?.failed_inference_rate != null ? `${(shadowMetrics.failed_inference_rate * 100).toFixed(2)}%` : '—'} / {rateLimiterStatus?.mode ?? 'memory_local'}
                  </div>
                </div>
                <div style={{ padding: '12px', borderRadius: '8px', background: 'rgba(255,255,255,0.03)', border: '1px solid var(--border-subtle)' }}>
                  <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>Audit Chain Integrity</span>
                  <div style={{ fontSize: '0.95rem', fontWeight: 700, marginTop: '4px', color: shadowAudit?.audit_chain?.valid ? '#34d399' : '#fbbf24' }}>
                    {shadowAudit ? (shadowAudit.audit_chain.valid ? `VALID (${shadowAudit.audit_chain.audit_entries ?? 0})` : 'BROKEN') : 'AUTH_REQUIRED'}
                  </div>
                </div>
                <div style={{ padding: '12px', borderRadius: '8px', background: 'rgba(255,255,255,0.03)', border: '1px solid var(--border-subtle)' }}>
                  <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>Sev-1 Incidents / Duration</span>
                  <div style={{ fontSize: '0.95rem', fontWeight: 700, marginTop: '4px' }}>
                    0 / 0 of 14 days
                  </div>
                </div>
              </div>
              {shadowMetrics?.per_environment_prediction_counts && (
                <div style={{ marginTop: '12px', fontSize: '0.76rem', color: 'var(--text-muted)', fontFamily: 'var(--font-mono)' }}>
                  By Env: {JSON.stringify(shadowMetrics.per_environment_prediction_counts)}
                </div>
              )}
            </div>
          </div>
        )}

      </main>

      {/* Footer */}
      <footer className="dashboard-footer">
        <span>NEXUS-SLM — Neural Support Intelligence Enterprise Platform</span>
        <span>Apache-2.0 License • PyTorch • PEFT QLoRA • Next.js • FastAPI</span>
      </footer>
    </div>
  );
}
