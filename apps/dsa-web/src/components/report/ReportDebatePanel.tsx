import React, { useState } from 'react';
import apiClient from '../../api/index';
import { toCamelCase } from '../../api/utils';
import { Card } from '../common';

interface AnalystItem {
  agentId: string;
  roleTitle: string;
  stance: 'bullish' | 'neutral' | 'bearish' | string;
  confidence: number;
  summary: string;
  evidence: string[];
  dataGaps: string[];
}

interface DebateMarketSnapshot {
  available?: boolean;
  ticker?: string;
  asOf?: string;
  closeAsOf?: string;
  adjCloseAsOf?: string;
  indicatorAsOf?: string;
  adjCloseLagging?: boolean;
  pendingAdjCloseDates?: string[];
  effectiveCutoffDate?: string | null;
  analysisMode?: 'historical_as_of' | 'latest_reanalysis' | 'latest' | string;
  requestedAsOfDate?: string | null;
  lastClose?: number;
  lastAdjClose?: number;
  priceSource?: string;
  bars?: number;
  adjBars?: number;
  reason?: string;
}

interface DebatePayload {
  ticker: string;
  framework: string;
  personaPackagingUsed: boolean;
  generatedAt: string;
  marketSnapshot?: DebateMarketSnapshot;
  analysts: AnalystItem[];
  debate: {
    bull: { roleTitle: string; thesis: string; arguments: string[]; invalidationConditions: string[] };
    bear: { roleTitle: string; thesis: string; arguments: string[]; downsideRisks: string[] };
  };
  riskManager: {
    roleTitle: string;
    verdict: string;
    killSwitchEngaged: boolean;
    maxSuggestedPositionPct: number;
    riskFlags: string[];
    note: string;
  };
  portfolioManager: {
    roleTitle: string;
    finalAction: string;
    maxSuggestedPositionPct: number;
    netAnalystStance: number;
    summary: string;
    autoTradeExecuted: boolean;
    governanceNotice: string;
  };
  ledger: {
    seqId: number;
    decisionId: string;
    entryHash: string;
  };
}

interface ReportDebatePanelProps {
  stockCode: string;
  sentimentScore?: number;
  actionLabel?: string;
  reportCreatedAt?: string;
  isHistory?: boolean;
}

const stanceBadgeClass = (stance: string): string => {
  if (stance === 'bullish') return 'border-success/40 bg-success/10 text-success';
  if (stance === 'bearish') return 'border-danger/40 bg-danger/10 text-danger';
  return 'border-border/60 bg-elevated/40 text-secondary-text';
};

const stanceLabel = (stance: string): string => {
  if (stance === 'bullish') return '偏多';
  if (stance === 'bearish') return '偏空';
  return '中性';
};

/**
 * TradingAgents 多智能体深度辩论面板（挂在 AI 快速报告下方）
 * 4 位客观职能型分析师 + 多空辩论 + 风控官（联动 Kill Switch）+ 组合经理 + 哈希链账本存证。
 */
export const ReportDebatePanel: React.FC<ReportDebatePanelProps> = ({
  stockCode,
  sentimentScore,
  actionLabel,
  reportCreatedAt,
  isHistory,
}) => {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [data, setData] = useState<DebatePayload | null>(null);

  const handleRunDebate = async (useLatestMarketData = false) => {
    if (!stockCode) return;
    setLoading(true);
    setError(null);
    try {
      const resp = await apiClient.post('/api/v1/quant/debate/run', {
        ticker: stockCode,
        sentiment_score: typeof sentimentScore === 'number' ? sentimentScore : null,
        action_label: actionLabel || null,
        as_of_date: reportCreatedAt || null,
        use_latest_market_data: useLatestMarketData,
      });
      setData(toCamelCase<DebatePayload>(resp.data));
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : '多智能体辩论请求失败';
      setError(msg);
    } finally {
      setLoading(false);
    }
  };

  return (
    <Card variant="bordered" padding="md" data-testid="report-debate-panel">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <span className="label-uppercase">多智能体深度辩论（TradingAgents）</span>
          <p className="mt-1 text-xs text-muted-text">
            上方单一 AI 报告为快速版；深度分析由 4 职能分析师 + 多空辩论 + 风控官 + 组合经理协同完成（无人物包装，不自动下单），结果记入哈希链账本。
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => void handleRunDebate(false)}
            disabled={loading}
            className="rounded-lg border border-primary/50 bg-primary/10 px-3 py-1.5 text-xs font-medium text-foreground transition-colors hover:bg-primary/20 disabled:opacity-50"
          >
            {loading
              ? '辩论推演中...'
              : data
                ? isHistory
                  ? '按报告时点重算'
                  : '重新发起深度辩论'
                : '发起多智能体深度辩论'}
          </button>
          {reportCreatedAt ? (
            <button
              type="button"
              onClick={() => void handleRunDebate(true)}
              disabled={loading}
              data-testid="debate-run-latest-btn"
              className="rounded-lg border border-border/70 bg-elevated/40 px-3 py-1.5 text-xs font-medium text-secondary-text transition-colors hover:text-foreground disabled:opacity-50"
            >
              按最新行情重新分析
            </button>
          ) : null}
        </div>
      </div>

      {error ? (
        <p role="alert" className="mt-3 text-xs text-danger">
          {error}
        </p>
      ) : null}

      {data ? (
        <div className="mt-4 space-y-4">
          {/* 行情数据日期与分口径提示 */}
          <div
            data-testid="debate-data-freshness"
            className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border/60 bg-elevated/20 px-3 py-2 text-xs"
          >
            <div className="flex flex-wrap items-center gap-2 text-foreground">
              <span className="font-medium">
                收盘价日期：
                <span className="font-mono">
                  {data.marketSnapshot?.available && (data.marketSnapshot?.closeAsOf || data.marketSnapshot?.asOf)
                    ? data.marketSnapshot.closeAsOf || data.marketSnapshot.asOf
                    : '暂无本地日线'}
                </span>
              </span>
              {data.marketSnapshot?.available && typeof data.marketSnapshot.lastClose === 'number' ? (
                <span className="font-mono text-secondary-text">
                  收盘 {data.marketSnapshot.lastClose.toFixed(2)}
                </span>
              ) : null}
              {data.marketSnapshot?.available && data.marketSnapshot?.adjCloseAsOf ? (
                <span
                  data-testid="debate-adj-indicator-date"
                  className={`rounded border px-1.5 py-0.5 text-[11px] font-mono ${
                    data.marketSnapshot.adjCloseLagging
                      ? 'border-warning/50 bg-warning/10 text-warning'
                      : 'border-border/60 text-muted-text'
                  }`}
                >
                  复权指标截至 {data.marketSnapshot.adjCloseAsOf}
                  {data.marketSnapshot.adjCloseLagging
                    ? `（待回补：${(data.marketSnapshot.pendingAdjCloseDates || []).join('、') || '最新增量日'}）`
                    : ''}
                </span>
              ) : null}
              {data.marketSnapshot?.analysisMode === 'historical_as_of' && data.marketSnapshot?.effectiveCutoffDate ? (
                <span className="rounded border border-border/60 px-1.5 py-0.5 text-[11px] text-muted-text">
                  历史报告口径（截至 {data.marketSnapshot.effectiveCutoffDate}）
                </span>
              ) : null}
              {data.marketSnapshot?.analysisMode === 'latest_reanalysis' ? (
                <span className="rounded border border-primary/40 bg-primary/10 px-1.5 py-0.5 text-[11px] text-foreground">
                  新分析（按最新行情重跑）
                </span>
              ) : null}
            </div>
            <span className="font-mono text-[11px] text-muted-text">
              生成时间：{data.generatedAt}
            </span>
          </div>

          {/* 4 位客观职能型分析师 */}
          <div className="grid grid-cols-1 gap-2.5 md:grid-cols-2">
            {data.analysts.map((a) => (
              <div
                key={a.agentId}
                className="rounded-lg border border-border/60 bg-elevated/30 p-3"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-semibold text-foreground">{a.roleTitle}</span>
                  <span
                    className={`rounded border px-1.5 py-0.5 text-[11px] ${stanceBadgeClass(a.stance)}`}
                  >
                    {stanceLabel(a.stance)} · {(a.confidence * 100).toFixed(0)}%
                  </span>
                </div>
                <p className="mt-1.5 text-xs leading-5 text-secondary-text">{a.summary}</p>
                {a.evidence.length > 0 ? (
                  <ul className="mt-1.5 list-disc space-y-0.5 pl-4 text-[11px] text-muted-text">
                    {a.evidence.map((ev, idx) => (
                      <li key={idx}>{ev}</li>
                    ))}
                  </ul>
                ) : null}
              </div>
            ))}
          </div>

          {/* 多空结构化辩论 */}
          <div className="grid grid-cols-1 gap-2.5 md:grid-cols-2">
            <div className="rounded-lg border border-success/30 bg-success/5 p-3">
              <div className="text-xs font-semibold text-success">{data.debate.bull.roleTitle}</div>
              <ul className="mt-1.5 list-disc space-y-1 pl-4 text-xs text-secondary-text">
                {data.debate.bull.arguments.map((arg, idx) => (
                  <li key={idx}>{arg}</li>
                ))}
              </ul>
            </div>
            <div className="rounded-lg border border-danger/30 bg-danger/5 p-3">
              <div className="text-xs font-semibold text-danger">{data.debate.bear.roleTitle}</div>
              <ul className="mt-1.5 list-disc space-y-1 pl-4 text-xs text-secondary-text">
                {data.debate.bear.arguments.map((arg, idx) => (
                  <li key={idx}>{arg}</li>
                ))}
              </ul>
            </div>
          </div>

          {/* 风控官 + 组合经理 + 账本哈希存证 */}
          <div className="rounded-lg border border-border/70 bg-elevated/40 p-3 space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="font-semibold text-foreground">
                {data.riskManager.roleTitle}：{data.riskManager.verdict}
                {data.riskManager.killSwitchEngaged ? '（Kill Switch 已熔断）' : ''}
              </span>
              <span className="font-semibold text-foreground">
                {data.portfolioManager.roleTitle}：{data.portfolioManager.finalAction}（建议上限{' '}
                {(data.portfolioManager.maxSuggestedPositionPct * 100).toFixed(0)}%）
              </span>
            </div>
            <p className="text-xs text-secondary-text">{data.portfolioManager.summary}</p>
            <p className="text-[11px] text-muted-text">{data.portfolioManager.governanceNotice}</p>
            <div className="flex flex-wrap items-center justify-between gap-2 border-t border-border/50 pt-2 text-[11px] font-mono text-muted-text">
              <span>账本序号 #{data.ledger.seqId}</span>
              <span>SHA-256: {data.ledger.entryHash.slice(0, 20)}...</span>
            </div>
          </div>
        </div>
      ) : null}
    </Card>
  );
};
