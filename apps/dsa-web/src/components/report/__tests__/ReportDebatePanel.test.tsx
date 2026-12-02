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

  it('passes reportCreatedAt as as_of_date, displays separate close/adj dates, and supports latest reanalysis', async () => {
    mockPost
      .mockResolvedValueOnce({
        data: {
          ticker: 'NVDA',
          framework: 'trading_agents_structure_v1',
          persona_packaging_used: false,
          generated_at: '2026-12-02T10:00:00Z',
          market_snapshot: {
            available: true,
            ticker: 'NVDA',
            as_of: '2026-12-01',
            close_as_of: '2026-12-01',
            adj_close_as_of: '2026-11-27',
            adj_close_lagging: true,
            pending_adj_close_dates: ['2026-11-30', '2026-12-01'],
            effective_cutoff_date: '2026-12-01',
            analysis_mode: 'historical_as_of',
            last_close: 156.67,
            last_adj_close: 150.49,
            bars: 756,
          },
          analysts: [
            {
              agent_id: 'technical_analyst',
              role_title: '技术与量价分析师',
              stance: 'neutral',
              confidence: 0.6,
              summary: 'NVDA 最新收盘 156.67（2026-12-01 普通收盘价）；连续复权指标截至 2026-11-27。',
              evidence: ['20日均线位置（截至 2026-11-27 复权序列）：低于 MA20'],
              data_gaps: ['复权收盘价待回补（2026-11-30、2026-12-01），连续复权指标截至 2026-11-27'],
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
      })
      .mockResolvedValueOnce({
        data: {
          ticker: 'NVDA',
          framework: 'trading_agents_structure_v1',
          persona_packaging_used: false,
          generated_at: '2026-12-02T10:05:00Z',
          market_snapshot: {
            available: true,
            ticker: 'NVDA',
            as_of: '2026-12-01',
            close_as_of: '2026-12-01',
            adj_close_as_of: '2026-12-01',
            adj_close_lagging: false,
            pending_adj_close_dates: [],
            analysis_mode: 'latest_reanalysis',
            last_close: 156.67,
            last_adj_close: 156.67,
            bars: 756,
          },
          analysts: [],
          debate: {
            bull: { role_title: '多头研究员', thesis: '', arguments: [], invalidation_conditions: [] },
            bear: { role_title: '空头研究员', thesis: '', arguments: [], downside_risks: [] },
          },
          risk_manager: {
            role_title: '风控官',
            verdict: 'APPROVE_RESEARCH',
            kill_switch_engaged: false,
            max_suggested_position_pct: 0.12,
            risk_flags: [],
            note: '',
          },
          portfolio_manager: {
            role_title: '组合经理',
            final_action: 'HOLD_WATCH',
            max_suggested_position_pct: 0.0,
            net_analyst_stance: 0,
            summary: '新分析完成。',
            auto_trade_executed: false,
            governance_notice: '绝不自动下单。',
          },
          ledger: {
            seq_id: 2,
            decision_id: 'dec-2',
            entry_hash: '1234567890abcdef1234567890abcdef',
          },
        },
      });

    render(
      <ReportDebatePanel
        stockCode="NVDA"
        sentimentScore={48}
        actionLabel="观望"
        reportCreatedAt="2026-12-02T09:00:00-05:00"
        isHistory
      />,
    );

    // 1. 默认按报告时点运行
    fireEvent.click(screen.getByRole('button', { name: '发起多智能体深度辩论' }));
    const freshness = await screen.findByTestId('debate-data-freshness');
    expect(mockPost).toHaveBeenNthCalledWith(1, '/api/v1/quant/debate/run', {
      ticker: 'NVDA',
      sentiment_score: 48,
      action_label: '观望',
      as_of_date: '2026-12-02T09:00:00-05:00',
      use_latest_market_data: false,
    });
    expect(freshness).toHaveTextContent('收盘价日期：2026-12-01');
    expect(freshness).toHaveTextContent('收盘 156.67');
    expect(freshness).toHaveTextContent('复权指标截至 2026-11-27（待回补：2026-11-30、2026-12-01）');
    expect(freshness).toHaveTextContent('历史报告口径（截至 2026-12-01）');

    // 2. 显式按最新行情重新分析
    fireEvent.click(screen.getByTestId('debate-run-latest-btn'));
    expect(await screen.findByText('新分析（按最新行情重跑）')).toBeInTheDocument();
    expect(mockPost).toHaveBeenNthCalledWith(2, '/api/v1/quant/debate/run', {
      ticker: 'NVDA',
      sentiment_score: 48,
      action_label: '观望',
      as_of_date: '2026-12-02T09:00:00-05:00',
      use_latest_market_data: true,
    });
  });
});
