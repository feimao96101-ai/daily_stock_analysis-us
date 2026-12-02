import { fireEvent, render, screen } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { ReportDebatePanel } from '../ReportDebatePanel';

const mockPost = vi.fn();

vi.mock('../../../api/index', () => ({
  default: {
    post: (...args: unknown[]) => mockPost(...args),
  },
}));

describe('ReportDebatePanel', () => {
  beforeEach(() => {
    mockPost.mockReset();
  });

  it('displays market snapshot data date and split-adjusted fallback badge after debate run', async () => {
    mockPost.mockResolvedValue({
      data: {
        ticker: 'NVDA',
        framework: 'trading_agents_structure_v1',
        persona_packaging_used: false,
        generated_at: '2026-12-02T10:00:00Z',
        market_snapshot: {
          available: true,
          ticker: 'NVDA',
          as_of: '2026-12-01',
          last_close: 156.67,
          price_source: 'close_split_adjusted_fallback',
          bars: 756,
        },
        analysts: [
          {
            agent_id: 'technical_analyst',
            role_title: '技术与量价分析师',
            stance: 'neutral',
            confidence: 0.6,
            summary: 'NVDA 截至 2026-12-01 收盘 156.67。',
            evidence: ['20日均线位置：低于 MA20'],
            data_gaps: [],
          },
        ],
        debate: {
          bull: {
            role_title: '多头研究员',
            thesis: '反弹修复',
            arguments: ['近两日连续回升'],
            invalidation_conditions: ['跌破前低'],
          },
          bear: {
            role_title: '空头研究员',
            thesis: '波动偏高',
            arguments: ['年化波动率偏高'],
            downside_risks: ['回调风险'],
          },
        },
        risk_manager: {
          role_title: '风控官',
          verdict: 'REDUCE_SIZE',
          kill_switch_engaged: false,
          max_suggested_position_pct: 0.05,
          risk_flags: ['波动率偏高'],
          note: '仅作研究参考',
        },
        portfolio_manager: {
          role_title: '组合经理',
          final_action: 'HOLD_WATCH',
          max_suggested_position_pct: 0.0,
          net_analyst_stance: 0,
          summary: '维持观望。',
          auto_trade_executed: false,
          governance_notice: '绝不自动下单。',
        },
        ledger: {
          seq_id: 1,
          decision_id: 'dec-1',
          entry_hash: 'abcdef1234567890abcdef1234567890',
        },
      },
    });

    render(<ReportDebatePanel stockCode="NVDA" sentimentScore={48} actionLabel="观望" />);
    fireEvent.click(screen.getByRole('button', { name: '发起多智能体深度辩论' }));

    const freshness = await screen.findByTestId('debate-data-freshness');
    expect(freshness).toHaveTextContent('行情数据日期：2026-12-01');
    expect(freshness).toHaveTextContent('收盘 156.67');
    expect(freshness).toHaveTextContent('拆股调整收盘价');
  });
});
