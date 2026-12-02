import React, { useCallback, useEffect, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import apiClient from '../api/index';
import { toCamelCase } from '../api/utils';
import { Card } from '../components/common';
import { LightweightKlineChart } from '../components/charts/LightweightKlineChart';

export type QuantTab = 'overview' | 'data' | 'factors' | 'validation' | 'rl' | 'ledger';

const QUANT_TABS: Array<{ id: QuantTab; label: string; desc: string }> = [
  { id: 'overview', label: '总览', desc: '量化平台全局状态、红线守卫与各模块汇总' },
  { id: 'data', label: '数据', desc: 'data/quant.db 数据集清单与 1 分钟/日线 K 线检视' },
  { id: 'factors', label: '因子', desc: '287 Vibe-Trading + 158 Alpha158 注册表与 IC 门禁' },
  { id: 'validation', label: '验证', desc: '第 1 期 8 大验证门禁、VectorBT 降级与 NautilusTrader 复核规范' },
  { id: 'rl', label: '强化学习', desc: 'FinRL + FinRL-X 模型与 Alpaca Paper 盘前风控 Dry-Run' },
  { id: 'ledger', label: '账本', desc: 'SHA-256 哈希链决策账本、完整性校验与 Kill Switch 总开关' },
];

interface RegistrySummary {
  dbPath: string;
  totalFactors: number;
  screeningEligibleCount: number;
  profileOnlyCount: number;
  alpha158Policy: string;
  byStatus: Record<string, number>;
  bySource: Array<{
    source: string;
    total: number;
    icPassed: number;
    icFailed: number;
    missingColumns: number;
    errors: number;
    screeningEligible: number;
  }>;
}

interface FactorRow {
  factorId: string;
  name: string;
  source: string;
  family: string;
  role: string;
  icStatus: string;
  screeningEligible: boolean;
  rankIcMean?: number | null;
  rankIcNwTstat?: number | null;
  topMinusBottomMean?: number | null;
  topQuantileTurnoverMean?: number | null;
  note: string;
}

interface ManifestResp {
  dbPath: string;
  tables: string[];
  datasets: Array<{
    datasetId: string;
    name: string;
    kind: string;
    path: string;
    fileSizeBytes?: number | null;
    rowCount?: number | null;
    tickerCount?: number | null;
    dateStart?: string | null;
    dateEnd?: string | null;
    dirtyDates: string[];
    meta?: {
      closeDateEnd?: string | null;
      adjCloseDateEnd?: string | null;
      pendingAdjCloseDates?: string[];
      pendingBackfillFields?: string[];
    };
  }>;
}

interface MethodologyResp {
  version: string;
  phase: string;
  alignedWith?: string;
  oneDayValidationDefaultView: string;
  oneDayValidationNote: string;
  vectorbtPolicy: {
    engine: string;
    role: string;
    canPassValidationGateAlone: boolean;
    note: string;
  };
  requiredGates: Array<{
    id: string;
    name: string;
    source: string;
    defaultThresholds: Record<string, unknown>;
  }>;
}

interface RLStatusResp {
  torchVersion: string;
  gymnasiumVersion: string;
  stableBaselines3Version: string;
  finrlInstalled: boolean;
  finrlXRepoPresent: boolean;
  supportedAlgorithms: string[];
  registeredModelsCount: number;
  executionPolicy: {
    autoTradingEnabled: boolean;
    paperDryRunOnly: boolean;
    liveOrdersBlocked: boolean;
    note: string;
  };
}

interface RLModelsResp {
  total: number;
  models: Array<{
    modelId: string;
    framework: string;
    algorithm: string;
    universe: string;
    status: string;
    trainStart?: string;
    trainEnd?: string;
    evalMetrics?: Record<string, unknown>;
  }>;
}

interface LedgerResp {
  total: number;
  chainVerification: {
    valid: boolean;
    checkedCount: number;
    brokenSeqId?: number | null;
    reason: string;
    headHash: string;
  };
  items: Array<{
    seqId: number;
    decisionId: string;
    eventType: string;
    ticker?: string | null;
    action?: string | null;
    prevHash: string;
    entryHash: string;
    createdAt: string;
  }>;
}

interface KillSwitchResp {
  engaged: boolean;
  reason: string;
  actor: string;
  updatedAt?: string | null;
  statePath: string;
}

const fmtPct = (v?: number | null): string =>
  typeof v === 'number' && Number.isFinite(v) ? `${(v * 100).toFixed(2)}%` : '--';

const fmtNum = (v?: number | null, digits = 4): string =>
  typeof v === 'number' && Number.isFinite(v) ? v.toFixed(digits) : '--';

const fmtBytes = (b?: number | null): string => {
  if (typeof b !== 'number' || !Number.isFinite(b)) return '--';
  if (b >= 1024 * 1024) return `${(b / (1024 * 1024)).toFixed(1)} MB`;
  if (b >= 1024) return `${(b / 1024).toFixed(1)} KB`;
  return `${b} B`;
};

const QuantPage: React.FC = () => {
  const [searchParams, setSearchParams] = useSearchParams();
  const rawTab = (searchParams.get('tab') || 'overview') as QuantTab;
  const activeTab: QuantTab = QUANT_TABS.some((t) => t.id === rawTab) ? rawTab : 'overview';

  const setTab = (tab: QuantTab) => {
    setSearchParams(tab === 'overview' ? {} : { tab });
  };

  const [summary, setSummary] = useState<RegistrySummary | null>(null);
  const [manifest, setManifest] = useState<ManifestResp | null>(null);
  const [methodology, setMethodology] = useState<MethodologyResp | null>(null);
  const [rlStatus, setRlStatus] = useState<RLStatusResp | null>(null);
  const [rlModels, setRlModels] = useState<RLModelsResp | null>(null);
  const [ledger, setLedger] = useState<LedgerResp | null>(null);
  const [killSwitch, setKillSwitch] = useState<KillSwitchResp | null>(null);

  // 因子筛选状态
  const [factors, setFactors] = useState<FactorRow[]>([]);
  const [factorsTotal, setFactorsTotal] = useState(0);
  const [sourceFilter, setSourceFilter] = useState('');
  const [onlyEligible, setOnlyEligible] = useState(false);
  const [searchText, setSearchText] = useState('');

  // Kill Switch 表单
  const [ksReason, setKsReason] = useState('');
  const [ksSubmitting, setKsSubmitting] = useState(false);

  // RL Dry-Run 演示状态
  const [dryRunResult, setDryRunResult] = useState<Record<string, unknown> | null>(null);
  const [dryRunLoading, setDryRunLoading] = useState(false);

  const loadCoreData = useCallback(() => {
    // 7 个只读接口各自独立渐进渲染，且统一经 toCamelCase 转换后端 snake_case 响应，
    // 防止任一慢请求阻塞整页或未转换字段触发 ErrorBoundary。
    void apiClient
      .get('/api/v1/quant/registry/summary')
      .then((res) => setSummary(toCamelCase<RegistrySummary>(res.data)))
      .catch(() => {});
    void apiClient
      .get('/api/v1/quant/data/manifest')
      .then((res) => setManifest(toCamelCase<ManifestResp>(res.data)))
      .catch(() => {});
    void apiClient
      .get('/api/v1/quant/validation/methodology')
      .then((res) => setMethodology(toCamelCase<MethodologyResp>(res.data)))
      .catch(() => {});
    void apiClient
      .get('/api/v1/quant/rl/status')
      .then((res) => setRlStatus(toCamelCase<RLStatusResp>(res.data)))
      .catch(() => {});
    void apiClient
      .get('/api/v1/quant/rl/models')
      .then((res) => setRlModels(toCamelCase<RLModelsResp>(res.data)))
      .catch(() => {});
    void apiClient
      .get('/api/v1/quant/ledger', { params: { limit: 30 } })
      .then((res) => setLedger(toCamelCase<LedgerResp>(res.data)))
      .catch(() => {});
    void apiClient
      .get('/api/v1/quant/governance/kill-switch')
      .then((res) => setKillSwitch(toCamelCase<KillSwitchResp>(res.data)))
      .catch(() => {});
  }, []);

  const loadFactors = useCallback(async () => {
    try {
      const params: Record<string, string | number | boolean> = { limit: 100, offset: 0 };
      if (sourceFilter) params.source = sourceFilter;
      if (onlyEligible) params.screening_eligible = true;
      if (searchText.trim()) params.search = searchText.trim();
      const resp = await apiClient.get('/api/v1/quant/registry/factors', { params });
      const parsed = toCamelCase<{ total: number; items: FactorRow[] }>(resp.data);
      setFactorsTotal(parsed?.total ?? 0);
      setFactors(Array.isArray(parsed?.items) ? parsed.items : []);
    } catch {
      setFactors([]);
    }
  }, [sourceFilter, onlyEligible, searchText]);

  useEffect(() => {
    loadCoreData();
  }, [loadCoreData]);

  useEffect(() => {
    if (activeTab === 'factors') {
      void loadFactors();
    }
  }, [activeTab, loadFactors]);

  const handleToggleKillSwitch = async (nextEngaged: boolean) => {
    setKsSubmitting(true);
    try {
      const resp = await apiClient.post('/api/v1/quant/governance/kill-switch', {
        engaged: nextEngaged,
        reason: ksReason.trim() || (nextEngaged ? '量化页人工触发全局熔断' : '量化页人工解除熔断'),
        actor: 'web_user',
      });
      setKillSwitch(toCamelCase<KillSwitchResp>(resp.data));
      setKsReason('');
      const ledResp = await apiClient.get('/api/v1/quant/ledger', { params: { limit: 30 } });
      setLedger(toCamelCase<LedgerResp>(ledResp.data));
    } finally {
      setKsSubmitting(false);
    }
  };

  const handleRunSampleDryRun = async () => {
    setDryRunLoading(true);
    try {
      const resp = await apiClient.post<Record<string, unknown>>('/api/v1/quant/rl/dry-run', {
        target_weights: { AAPL: 0.04, MSFT: 0.04, NVDA: 0.04 },
        latest_prices: { AAPL: 220.0, MSFT: 420.0, NVDA: 140.0 },
        current_positions: {},
        account_equity: 100000,
        cash_available: 100000,
        dry_run: true,
      });
      setDryRunResult(resp.data);
    } finally {
      setDryRunLoading(false);
    }
  };

  return (
    <div className="mx-auto max-w-[1600px] space-y-5 px-4 py-5 sm:px-6 lg:px-8" data-testid="quant-page">
      {/* 顶部标题与 6 子页切换栏 */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold text-foreground">量化研究与治理中心</h1>
          <p className="text-xs text-secondary-text">
            {QUANT_TABS.find((t) => t.id === activeTab)?.desc}
          </p>
        </div>

        <div className="flex flex-wrap gap-1.5" role="tablist" aria-label="量化分区子页">
          {QUANT_TABS.map((t) => (
            <button
              key={t.id}
              type="button"
              role="tab"
              aria-selected={activeTab === t.id}
              onClick={() => setTab(t.id)}
              className={`rounded-xl border px-3 py-1.5 text-xs font-medium transition-colors ${
                activeTab === t.id
                  ? 'border-primary/70 bg-primary/15 text-foreground'
                  : 'border-border/60 bg-card/50 text-secondary-text hover:text-foreground'
              }`}
            >
              {t.label}
            </button>
          ))}
        </div>
      </div>

      {/* 子页 1：总览 */}
      {activeTab === 'overview' ? (
        <div className="space-y-4" data-testid="quant-tab-overview">
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
            <Card variant="bordered" padding="md">
              <span className="label-uppercase">因子注册表（data/quant.db）</span>
              <p className="mt-2 font-mono text-2xl font-semibold text-foreground">
                {summary?.totalFactors ?? '--'}
              </p>
              <p className="mt-1 text-xs text-muted-text">
                可选股：{summary?.screeningEligibleCount ?? '--'} · Alpha158 仅画像：
                {summary?.profileOnlyCount ?? '--'}
              </p>
            </Card>

            <Card variant="bordered" padding="md">
              <span className="label-uppercase">数据集清单</span>
              <p className="mt-2 font-mono text-2xl font-semibold text-foreground">
                {manifest?.datasets?.length ?? '--'}
              </p>
              <p className="mt-1 text-xs text-muted-text">
                独立表数量：{manifest?.tables?.length ?? '--'}（不碰 stock_analysis.db）
              </p>
              {(() => {
                const sp500 = manifest?.datasets?.find((d) => d.datasetId === 'sp500_daily_3y');
                const closeEnd = sp500?.meta?.closeDateEnd || sp500?.dateEnd?.slice(0, 10) || '--';
                const adjEnd = sp500?.meta?.adjCloseDateEnd;
                const pendingCount = sp500?.meta?.pendingAdjCloseDates?.length || 0;
                return (
                  <div className="mt-1 space-y-0.5 font-mono text-[11px] text-secondary-text" data-testid="quant-daily-as-of">
                    <div>收盘价截至：{closeEnd}</div>
                    {adjEnd ? (
                      <div className={pendingCount > 0 ? 'text-warning' : 'text-muted-text'}>
                        复权价截至：{adjEnd}
                        {pendingCount > 0 ? `（待回补 ${pendingCount} 日）` : ''}
                      </div>
                    ) : null}
                  </div>
                );
              })()}
            </Card>

            <Card variant="bordered" padding="md">
              <span className="label-uppercase">强化学习模型（Dry-Run Only）</span>
              <p className="mt-2 font-mono text-2xl font-semibold text-foreground">
                {rlStatus?.registeredModelsCount ?? '--'}
              </p>
              <p className="mt-1 text-xs text-muted-text">
                自动交易：{rlStatus?.executionPolicy?.autoTradingEnabled ? '开启' : '严禁（已锁死）'}
              </p>
            </Card>

            <Card variant="bordered" padding="md">
              <span className="label-uppercase">治理总开关 & 哈希链</span>
              <p
                className={`mt-2 font-mono text-2xl font-semibold ${
                  killSwitch?.engaged ? 'text-danger' : 'text-success'
                }`}
              >
                {killSwitch?.engaged ? '已熔断' : '正常'}
              </p>
              <p className="mt-1 text-xs text-muted-text">
                账本记录：{ledger?.total ?? '--'} · 校验：
                {ledger ? (ledger.chainVerification?.valid ? '完整' : '异常') : '--'}
              </p>
            </Card>
          </div>

          {summary?.bySource?.length ? (
            <Card variant="bordered" padding="md">
              <span className="label-uppercase">各因子家族验证汇总</span>
              <div className="mt-3 overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-border/60 text-muted-text">
                    <tr>
                      <th className="py-2 pr-4">来源家族</th>
                      <th className="py-2 pr-4">入库总数</th>
                      <th className="py-2 pr-4">IC 通过</th>
                      <th className="py-2 pr-4">IC 未过</th>
                      <th className="py-2 pr-4">缺基本面列</th>
                      <th className="py-2 pr-4">异常</th>
                      <th className="py-2">可进选股</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-border/40 font-mono">
                    {summary.bySource.map((row) => (
                      <tr key={row.source}>
                        <td className="py-2 pr-4 font-sans text-foreground">{row.source}</td>
                        <td className="py-2 pr-4">{row.total}</td>
                        <td className="py-2 pr-4 text-success">{row.icPassed}</td>
                        <td className="py-2 pr-4 text-muted-text">{row.icFailed}</td>
                        <td className="py-2 pr-4 text-warning">{row.missingColumns}</td>
                        <td className="py-2 pr-4 text-danger">{row.errors}</td>
                        <td className="py-2 font-semibold text-foreground">{row.screeningEligible}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="mt-2 text-xs text-muted-text">{summary.alpha158Policy}</p>
            </Card>
          ) : null}
        </div>
      ) : null}

      {/* 子页 2：数据 */}
      {activeTab === 'data' ? (
        <div className="space-y-4" data-testid="quant-tab-data">
          <Card variant="bordered" padding="md">
            <span className="label-uppercase">已登记数据集清单（data_manifest）</span>
            <div className="mt-3 overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-border/60 text-muted-text">
                  <tr>
                    <th className="py-2 pr-4">数据集 ID</th>
                    <th className="py-2 pr-4">名称</th>
                    <th className="py-2 pr-4">类型</th>
                    <th className="py-2 pr-4">大小</th>
                    <th className="py-2 pr-4">行数</th>
                    <th className="py-2 pr-4">区间</th>
                    <th className="py-2">已排除脏日</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border/40">
                  {(manifest?.datasets || []).map((ds) => (
                    <tr key={ds.datasetId}>
                      <td className="py-2 pr-4 font-mono text-foreground">{ds.datasetId}</td>
                      <td className="py-2 pr-4">{ds.name}</td>
                      <td className="py-2 pr-4 font-mono text-muted-text">{ds.kind}</td>
                      <td className="py-2 pr-4 font-mono">{fmtBytes(ds.fileSizeBytes)}</td>
                      <td className="py-2 pr-4 font-mono">{ds.rowCount?.toLocaleString() ?? '--'}</td>
                      <td className="py-2 pr-4 font-mono">
                        {ds.dateStart ? `${ds.dateStart.slice(0, 10)} ~ ${(ds.dateEnd || '').slice(0, 10)}` : '--'}
                      </td>
                      <td className="py-2 font-mono text-warning">
                        {ds.dirtyDates?.length ? ds.dirtyDates.join(', ') : '无'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>

          <LightweightKlineChart
            ticker="AAPL"
            candidateTickers={['AAPL', 'MSFT', 'NVDA', 'AMZN', 'META', 'SPY']}
            allowTickerInput
            heading="美股日线 / 1 分钟 Parquet K 线检视（lightweight-charts）"
            height={320}
            defaultExpanded
          />
        </div>
      ) : null}

      {/* 子页 3：因子 */}
      {activeTab === 'factors' ? (
        <div className="space-y-4" data-testid="quant-tab-factors">
          <Card variant="bordered" padding="md">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2">
                <select
                  aria-label="按来源筛选因子"
                  value={sourceFilter}
                  onChange={(e) => setSourceFilter(e.target.value)}
                  className="input-surface h-8 rounded-lg border px-2 text-xs"
                >
                  <option value="">全部来源（{summary?.totalFactors ?? 445}）</option>
                  <option value="vibe_qlib158">vibe_qlib158</option>
                  <option value="vibe_alpha101">vibe_alpha101</option>
                  <option value="vibe_academic">vibe_academic</option>
                  <option value="vibe_fundamental">vibe_fundamental</option>
                  <option value="dsa_alpha158">dsa_alpha158（仅画像）</option>
                </select>
                <input
                  type="text"
                  value={searchText}
                  onChange={(e) => setSearchText(e.target.value)}
                  placeholder="搜索因子 ID / 名称"
                  className="input-surface h-8 w-48 rounded-lg border px-2 text-xs"
                />
                <label className="flex items-center gap-1.5 text-xs text-secondary-text">
                  <input
                    type="checkbox"
                    checked={onlyEligible}
                    onChange={(e) => setOnlyEligible(e.target.checked)}
                  />
                  仅看通过 IC 且可进选股
                </label>
              </div>
              <span className="text-xs font-mono text-muted-text">共匹配 {factorsTotal} 条</span>
            </div>

            <div className="mt-3 overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-border/60 text-muted-text">
                  <tr>
                    <th className="py-2 pr-3">因子 ID</th>
                    <th className="py-2 pr-3">来源</th>
                    <th className="py-2 pr-3">角色</th>
                    <th className="py-2 pr-3">IC 状态</th>
                    <th className="py-2 pr-3">RankIC</th>
                    <th className="py-2 pr-3">NW-t</th>
                    <th className="py-2 pr-3">Q5-Q1</th>
                    <th className="py-2">选股资格</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border/40 font-mono">
                  {factors.map((f) => (
                    <tr key={f.factorId}>
                      <td className="py-2 pr-3 text-foreground">{f.factorId}</td>
                      <td className="py-2 pr-3 text-muted-text">{f.source}</td>
                      <td className="py-2 pr-3">
                        {f.role === 'profile_only' ? '仅画像' : '候选信号'}
                      </td>
                      <td className="py-2 pr-3">{f.icStatus}</td>
                      <td className="py-2 pr-3">{fmtNum(f.rankIcMean, 4)}</td>
                      <td className="py-2 pr-3">{fmtNum(f.rankIcNwTstat, 2)}</td>
                      <td className="py-2 pr-3">{fmtPct(f.topMinusBottomMean)}</td>
                      <td className="py-2">
                        <span className={f.screeningEligible ? 'text-success font-semibold' : 'text-muted-text'}>
                          {f.screeningEligible ? '允许' : '拦截'}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
        </div>
      ) : null}

      {/* 子页 4：验证 */}
      {activeTab === 'validation' ? (
        <div className="space-y-4" data-testid="quant-tab-validation">
          <Card variant="bordered" padding="md">
            <span className="label-uppercase">第 1 期验证方法论与红线政策</span>
            <div className="mt-3 space-y-2 text-xs text-secondary-text">
              <p>
                <strong className="text-foreground">1 日验证默认口径：</strong>
                {methodology?.oneDayValidationNote || '默认仅持仓口径（position_only）'}
              </p>
              <p>
                <strong className="text-foreground">VectorBT 定位：</strong>
                {methodology?.vectorbtPolicy?.note || '降级为 screening_only，不得单独放行。'}
              </p>
            </div>
            <div className="mt-4 grid grid-cols-1 gap-2.5 md:grid-cols-2">
              {(methodology?.requiredGates || []).map((g) => (
                <div key={g.id} className="rounded-lg border border-border/60 bg-elevated/30 p-3">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-semibold text-foreground">{g.name}</span>
                    <span className="text-[11px] font-mono text-muted-text">{g.source}</span>
                  </div>
                  <p className="mt-1.5 font-mono text-[11px] text-muted-text">
                    {JSON.stringify(g.defaultThresholds)}
                  </p>
                </div>
              ))}
            </div>
          </Card>
        </div>
      ) : null}

      {/* 子页 5：强化学习 */}
      {activeTab === 'rl' ? (
        <div className="space-y-4" data-testid="quant-tab-rl">
          <Card variant="bordered" padding="md">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <span className="label-uppercase">FinRL + FinRL-X 运行时与安全红线</span>
                <p className="mt-1 text-xs text-muted-text">
                  {rlStatus?.executionPolicy?.note || '仅允许 Alpaca Paper Dry-Run，严禁自动交易。'}
                </p>
              </div>
              <button
                type="button"
                onClick={() => void handleRunSampleDryRun()}
                disabled={dryRunLoading}
                className="rounded-lg border border-primary/50 bg-primary/10 px-3 py-1.5 text-xs font-medium text-foreground"
              >
                {dryRunLoading ? '推演中...' : '运行盘前风控 Dry-Run 演示'}
              </button>
            </div>

            {rlStatus ? (
              <div className="mt-3 flex flex-wrap gap-3 font-mono text-xs text-secondary-text">
                <span>PyTorch {rlStatus.torchVersion}</span>
                <span>SB3 {rlStatus.stableBaselines3Version}</span>
                <span>Gymnasium {rlStatus.gymnasiumVersion}</span>
                <span>FinRL: {rlStatus.finrlInstalled ? '已装' : '未装'}</span>
                <span>FinRL-X: {rlStatus.finrlXRepoPresent ? '已接入' : '未接入'}</span>
              </div>
            ) : null}

            {dryRunResult ? (
              <pre className="mt-3 max-h-56 overflow-auto rounded-lg border border-border/60 bg-elevated/40 p-3 font-mono text-[11px] text-secondary-text">
                {JSON.stringify(dryRunResult, null, 2)}
              </pre>
            ) : null}
          </Card>

          <Card variant="bordered" padding="md">
            <span className="label-uppercase">已登记强化学习模型（rl_models）</span>
            <div className="mt-3 overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-border/60 text-muted-text">
                  <tr>
                    <th className="py-2 pr-4">模型 ID</th>
                    <th className="py-2 pr-4">算法</th>
                    <th className="py-2 pr-4">标的池</th>
                    <th className="py-2 pr-4">状态</th>
                    <th className="py-2 pr-4">训练区间</th>
                    <th className="py-2">OOS 收益 / 夏普</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border/40 font-mono">
                  {(rlModels?.models || []).map((m) => {
                    const em = (m.evalMetrics || {}) as Record<string, number>;
                    return (
                      <tr key={m.modelId}>
                        <td className="py-2 pr-4 text-foreground">{m.modelId}</td>
                        <td className="py-2 pr-4">{m.algorithm}</td>
                        <td className="py-2 pr-4">{m.universe}</td>
                        <td className="py-2 pr-4">{m.status}</td>
                        <td className="py-2 pr-4">
                          {m.trainStart} ~ {m.trainEnd}
                        </td>
                        <td className="py-2">
                          {fmtPct(em.oosTotalReturn)} / {fmtNum(em.oosSharpeAnn, 3)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </Card>
        </div>
      ) : null}

      {/* 子页 6：账本 & Kill Switch */}
      {activeTab === 'ledger' ? (
        <div className="space-y-4" data-testid="quant-tab-ledger">
          <Card variant="bordered" padding="md">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <span className="label-uppercase">全局总开关（Kill Switch）</span>
                <p className="mt-1 text-xs text-secondary-text">
                  当前状态：
                  <strong className={killSwitch?.engaged ? 'text-danger' : 'text-success'}>
                    {killSwitch?.engaged ? '已熔断（拦截辩论建仓与 RL 推演）' : '正常运行'}
                  </strong>
                  {killSwitch?.reason ? ` · 原因：${killSwitch.reason}` : ''}
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <input
                  type="text"
                  value={ksReason}
                  onChange={(e) => setKsReason(e.target.value)}
                  placeholder="操作原因（写入哈希链）"
                  className="input-surface h-8 w-52 rounded-lg border px-2 text-xs"
                />
                <button
                  type="button"
                  disabled={ksSubmitting}
                  onClick={() => void handleToggleKillSwitch(!killSwitch?.engaged)}
                  className={`rounded-lg border px-3 py-1.5 text-xs font-medium ${
                    killSwitch?.engaged
                      ? 'border-success/60 bg-success/10 text-success'
                      : 'border-danger/60 bg-danger/10 text-danger'
                  }`}
                >
                  {killSwitch?.engaged ? '解除总开关熔断' : '开启总开关熔断'}
                </button>
              </div>
            </div>
          </Card>

          <Card variant="bordered" padding="md">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="label-uppercase">SHA-256 哈希链决策账本（decision_ledger）</span>
              <span
                className={`text-xs font-mono ${
                  ledger?.chainVerification?.valid ? 'text-success' : 'text-danger'
                }`}
              >
                {ledger?.chainVerification?.valid ? '链校验通过' : '链校验异常'}（已验{' '}
                {ledger?.chainVerification?.checkedCount ?? 0} 条）
              </span>
            </div>

            <div className="mt-3 overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-border/60 text-muted-text">
                  <tr>
                    <th className="py-2 pr-3">#</th>
                    <th className="py-2 pr-3">事件类型</th>
                    <th className="py-2 pr-3">标的</th>
                    <th className="py-2 pr-3">动作</th>
                    <th className="py-2 pr-3">SHA-256 Entry Hash</th>
                    <th className="py-2">时间（UTC）</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border/40 font-mono">
                  {(ledger?.items || []).map((it) => (
                    <tr key={it.seqId}>
                      <td className="py-2 pr-3">{it.seqId}</td>
                      <td className="py-2 pr-3">{it.eventType}</td>
                      <td className="py-2 pr-3">{it.ticker || '--'}</td>
                      <td className="py-2 pr-3 text-foreground">{it.action || '--'}</td>
                      <td className="py-2 pr-3 text-muted-text">
                        {it.entryHash ? `${it.entryHash.slice(0, 20)}...` : '--'}
                      </td>
                      <td className="py-2 text-muted-text">{it.createdAt}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
        </div>
      ) : null}
    </div>
  );
};

export default QuantPage;
