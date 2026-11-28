import { render, screen } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { quantApi } from '../../../api/quant';
import { QuantFactorPanel } from '../QuantFactorPanel';

vi.mock('../../../api/quant', () => ({
  quantApi: {
    getFactors: vi.fn(),
  },
}));

const basePanel = {
  available: true,
  model: 'LightGBM (Alpha158)',
  walkForward: [],
  avgPearsonIc: -0.0004,
  avgSpearmanIc: -0.002,
  avgLongNetPctPerDay: -0.228,
  alphaVerdict: { level: 'no_alpha', note: 'OOS IC 接近 0，因子分只作描述性画像' },
  compositeIcByYear: [{ year: 2025, ic: 0.0182 }],
  compositeNote: '透明合成因子分口径说明',
  universeSize: 481,
  snapshotAsOf: '2026-11-25',
  caveats: ['幸存者偏差：universe 是当前 S&P500 成分股'],
  items: [
    {
      code: 'AAPL',
      available: true,
      bars: 195,
      asOf: '2026-11-25',
      dataSource: 'YfinanceFetcher',
      modelScorePct: 0.074,
      modelPercentile: 0.2,
      compositeZ: 0.0604,
      universePercentile: 66.5,
      signal: 'profile_mid',
      categoryScores: {
        trend: { label: '趋势/动量', score: 49.6, meanZ: -0.02 },
        volume: { label: '量能', score: 52.0, meanZ: 0.12 },
      },
      displayFeatures: [],
      topFeatures: [{ name: 'VMA5', label: '5日均量', category: 'volume', value: 1.2, z: 3.0 }],
    },
  ],
};

describe('QuantFactorPanel', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it('shows the AI conclusion side by side with the quant factor percentile', async () => {
    vi.mocked(quantApi.getFactors).mockResolvedValue(basePanel as never);

    render(
      <QuantFactorPanel
        stockCode="AAPL"
        language="zh"
        actionLabel="观望"
        sentimentScore={55}
      />,
    );

    expect(await screen.findByText('Alpha158 因子画像')).toBeInTheDocument();
    expect(screen.getByText('AI 报告结论')).toBeInTheDocument();
    expect(screen.getByText('量化因子分')).toBeInTheDocument();
    expect(screen.getByText('观望')).toBeInTheDocument();
    expect(screen.getByText(/66\.5/)).toBeInTheDocument();
    // No bullish/bearish comparison against the AI conclusion is rendered.
    expect(screen.queryByText(/方向一致|方向不一致|一方没有明确方向/)).not.toBeInTheDocument();
    expect(screen.getByText(/该模型 walk-forward 验证的 OOS IC 接近 0/)).toBeInTheDocument();
    expect(screen.getByText(/趋势\/动量/)).toBeInTheDocument();
    expect(screen.getByText('VMA5')).toBeInTheDocument();
  });

  it('labels a high percentile as a neutral profile bucket, not a direction', async () => {
    vi.mocked(quantApi.getFactors).mockResolvedValue({
      ...basePanel,
      items: [{ ...basePanel.items[0], universePercentile: 93.8, signal: 'profile_high' }],
    } as never);

    render(<QuantFactorPanel stockCode="NVDA" language="zh" actionLabel="买入" />);

    expect(await screen.findByText('画像分位 高 · 94%')).toBeInTheDocument();
    expect(screen.queryByText(/偏多|偏空|方向一致/)).not.toBeInTheDocument();
  });

  it('shows the market guard for non-US codes instead of a score', async () => {
    vi.mocked(quantApi.getFactors).mockResolvedValue({
      available: true,
      walkForward: [],
      caveats: [],
      items: [
        {
          code: '600519',
          available: false,
          reason: 'unsupported_market',
          hint: 'Alpha158 因子模型只在美股 universe 上训练，非美股代码不支持。',
          bars: 0,
          categoryScores: {},
          displayFeatures: [],
          topFeatures: [],
        },
      ],
    } as never);

    render(<QuantFactorPanel stockCode="600519" language="zh" actionLabel="观望" />);
    expect(await screen.findByText(/非美股代码不支持/)).toBeInTheDocument();
    expect(screen.queryByText('量化因子分')).not.toBeInTheDocument();
  });

  it('falls back to a hint when the model is not trained', async () => {
    vi.mocked(quantApi.getFactors).mockResolvedValue({
      available: false,
      reason: 'model_not_trained',
      hint: '运行 `python scripts/train_alpha158.py --snapshot` 后可用',
      walkForward: [],
      caveats: [],
      items: [],
    } as never);

    render(<QuantFactorPanel stockCode="AAPL" language="zh" />);
    expect(await screen.findByText(/train_alpha158\.py/)).toBeInTheDocument();
  });
});
