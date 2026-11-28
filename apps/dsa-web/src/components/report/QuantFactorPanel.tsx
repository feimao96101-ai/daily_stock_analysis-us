import type React from 'react';
import { useEffect, useState } from 'react';
import { quantApi, type QuantItem, type QuantPanelResponse } from '../../api/quant';
import type { ReportLanguage } from '../../types/analysis';
import { Badge, Card } from '../common';
import { DashboardPanelHeader } from '../dashboard';
import { getReportText } from '../../utils/reportLanguage';

interface QuantFactorPanelProps {
  stockCode: string;
  language?: ReportLanguage;
  action?: string | null;
  actionLabel?: string | null;
  sentimentScore?: number;
}

const CATEGORY_ORDER = ['trend', 'volume', 'volatility', 'kbar', 'price'];
const bullishActions = new Set(['buy', 'add']);
const bearishActions = new Set(['sell', 'reduce', 'avoid']);

const stanceOf = (action?: string | null): 'bullish' | 'bearish' | 'neutral' => {
  const key = (action || '').toLowerCase();
  if (bullishActions.has(key)) return 'bullish';
  if (bearishActions.has(key)) return 'bearish';
  return 'neutral';
};

const signalVariant = (signal?: string | null): 'success' | 'danger' | 'info' | 'default' => {
  if (signal === 'quant_bullish') return 'success';
  if (signal === 'quant_bearish') return 'danger';
  if (signal === 'quant_neutral') return 'info';
  return 'default';
};

const signalLabel = (signal: string | undefined | null, text: Record<string, string>): string => {
  if (signal === 'quant_bullish') return text.signalBullish;
  if (signal === 'quant_bearish') return text.signalBearish;
  if (signal === 'quant_neutral') return text.signalNeutral;
  return text.signalUnknown;
};

const formatPct = (value: number | null | undefined, digits = 2): string => {
  if (value === null || value === undefined || !Number.isFinite(value)) return '-';
  return `${value.toFixed(digits)}%`;
};

const formatIc = (value: number | null | undefined): string => {
  if (value === null || value === undefined || !Number.isFinite(value)) return '-';
  return value.toFixed(4);
};

export const QuantFactorPanel: React.FC<QuantFactorPanelProps> = ({
  stockCode,
  language = 'zh',
  action,
  actionLabel,
  sentimentScore,
}) => {
  const text = getReportText(language).quantPanel as Record<string, string>;
  // One state object keyed by the requested code: a code change leaves the old
  // state stale, which the render path below reads as "loading".
  const [state, setState] = useState<{
    code: string;
    status: 'loading' | 'failed' | 'ok';
    panel: QuantPanelResponse | null;
  }>({ code: stockCode, status: 'loading', panel: null });

  useEffect(() => {
    let cancelled = false;
    quantApi
      .getFactors({ code: stockCode })
      .then((response) => {
        if (!cancelled) setState({ code: stockCode, status: 'ok', panel: response });
      })
      .catch(() => {
        if (!cancelled) setState({ code: stockCode, status: 'failed', panel: null });
      });
    return () => {
      cancelled = true;
    };
  }, [stockCode]);

  const loading = state.code !== stockCode || state.status === 'loading';
  const failed = state.code === stockCode && state.status === 'failed';
  const panel = state.code === stockCode ? state.panel : null;

  if (loading) {
    return (
      <Card padding="md" variant="bordered">
        <DashboardPanelHeader eyebrow={text.eyebrow} title={text.title} />
        <p className="text-sm text-muted-text">{text.loading}</p>
      </Card>
    );
  }

  if (failed || !panel) {
    return (
      <Card padding="md" variant="bordered">
        <DashboardPanelHeader eyebrow={text.eyebrow} title={text.title} />
        <p className="text-sm text-muted-text">{text.failed}</p>
      </Card>
    );
  }

  if (!panel.available) {
    return (
      <Card padding="md" variant="bordered">
        <DashboardPanelHeader eyebrow={text.eyebrow} title={text.title} />
        <p className="text-sm text-muted-text">{panel.hint || text.notTrained}</p>
      </Card>
    );
  }

  const item: QuantItem | undefined = panel.items.find((each) => each.code === stockCode) || panel.items[0];
  if (!item || !item.available) {
    return (
      <Card padding="md" variant="bordered">
        <DashboardPanelHeader eyebrow={text.eyebrow} title={text.title} />
        <p className="text-sm text-muted-text">{item?.hint || item?.reason || text.noData}</p>
      </Card>
    );
  }

  const percentile = Number.isFinite(item.universePercentile) ? (item.universePercentile as number) : null;
  const llmStance = stanceOf(action);
  const quantStance =
    item.signal === 'quant_bullish' ? 'bullish' : item.signal === 'quant_bearish' ? 'bearish' : 'neutral';
  const comparison =
    llmStance === 'neutral' || quantStance === 'neutral'
      ? text.compareNeutral
      : llmStance === quantStance
        ? text.compareAgree
        : text.compareConflict;

  const categories = CATEGORY_ORDER
    .map((key) => item.categoryScores[key])
    .filter((entry) => entry && Number.isFinite(entry.score));

  const verdict = panel.alphaVerdict || {};
  const showWarning = verdict.level === 'no_alpha' || verdict.level === 'weak';

  return (
    <Card padding="md" variant="bordered">
      <DashboardPanelHeader
        eyebrow={text.eyebrow}
        title={text.title}
        actions={
          <Badge variant={signalVariant(item.signal)}>
            {signalLabel(item.signal, text)}
            {percentile !== null ? ` · ${percentile.toFixed(0)}%` : ''}
          </Badge>
        }
      />

      {/* AI 结论 vs 量化因子：并排对照 */}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        <div className="rounded-xl border border-subtle bg-card/70 p-3">
          <p className="label-uppercase">{text.llmSide}</p>
          <div className="mt-2 flex items-center gap-2">
            <span className="text-lg font-semibold text-foreground">{actionLabel || text.noValue}</span>
            {Number.isFinite(sentimentScore) ? (
              <span className="text-xs text-muted-text">
                {text.sentiment}: {sentimentScore}
              </span>
            ) : null}
          </div>
        </div>

        <div className="rounded-xl border border-subtle bg-card/70 p-3">
          <p className="label-uppercase">{text.quantSide}</p>
          <div className="mt-2 flex items-center gap-2">
            <span className="text-lg font-semibold text-foreground">
              {percentile !== null ? percentile.toFixed(1) : text.noValue}
              {percentile !== null ? '%' : ''}
            </span>
            <span className="text-xs text-muted-text">{text.percentileHint}</span>
          </div>
          <div className="mt-2 h-2 w-full rounded-full bg-elevated">
            <div
              className="h-2 rounded-full bg-cyan"
              style={{ width: `${Math.max(0, Math.min(100, percentile ?? 0))}%` }}
            />
          </div>
          <p className="mt-2 text-xs text-muted-text">
            {text.modelScore}: {formatPct(item.modelScorePct, 3)} ·
            {item.modelPercentile !== null && item.modelPercentile !== undefined ? ` ${item.modelPercentile.toFixed(1)}%` : ''} ·
            {text.bars}: {item.bars}
            {item.asOf ? ` · ${item.asOf}` : ''}
          </p>
        </div>
      </div>

      <p className="mt-3 text-xs text-secondary-text">{comparison}</p>

      {categories.length > 0 && (
        <div className="mt-4">
          <p className="label-uppercase">{text.categories}</p>
          <div className="mt-2 grid grid-cols-2 gap-2 sm:grid-cols-3">
            {categories.map((category) => (
              <div key={category.label} className="rounded-lg border border-subtle bg-elevated/60 p-2">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs text-secondary-text">{category.label}</span>
                  <span className="text-xs font-semibold text-foreground">{category.score.toFixed(0)}</span>
                </div>
                <div className="mt-1 h-1.5 w-full rounded-full bg-elevated">
                  <div
                    className="h-1.5 rounded-full bg-cyan"
                    style={{ width: `${Math.max(0, Math.min(100, category.score))}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {item.topFeatures.length > 0 && (
        <div className="mt-4">
          <p className="label-uppercase">{text.topFactors}</p>
          <div className="mt-2 flex flex-wrap gap-2">
            {item.topFeatures.map((feature) => (
              <span
                key={feature.name}
                className="rounded-lg border border-subtle bg-elevated/60 px-2 py-1 text-xs text-secondary-text"
              >
                {feature.name}
                <span className="ml-1 font-semibold text-foreground">
                  {feature.z >= 0 ? '+' : ''}
                  {feature.z.toFixed(1)}
                </span>
              </span>
            ))}
          </div>
        </div>
      )}

      <div className="mt-4 border-t border-subtle pt-3">
        <p className="label-uppercase">{text.validation}</p>
        {showWarning && (
          <p className="mt-1 text-xs text-warning">{text.warning}</p>
        )}
        <p className="mt-1 text-xs text-muted-text">
          {text.ic}: {formatIc(panel.avgPearsonIc)} · {text.spearmanIc}: {formatIc(panel.avgSpearmanIc)} ·
          {verdict.note ? ` ${verdict.note}` : ''}
        </p>
        {panel.compositeIcByYear && panel.compositeIcByYear.length > 0 && (
          <p className="mt-1 text-xs text-muted-text">
            {panel.compositeNote || ''}
            {' '}
            {panel.compositeIcByYear.map((fold) => `${fold.year}: ${formatIc(fold.ic)}`).join(' · ')}
          </p>
        )}
        <p className="mt-1 text-xs text-muted-text">
          {text.netLong}: {formatPct(panel.avgLongNetPctPerDay, 3)} · {text.universe}: {panel.universeSize ?? '-'}
          {panel.snapshotAsOf ? ` (${panel.snapshotAsOf})` : ''}
        </p>
        {panel.caveats.length > 0 && (
          <p className="mt-1 text-xs text-muted-text">{text.caveats} {panel.caveats.join(' / ')}</p>
        )}
      </div>
    </Card>
  );
};
