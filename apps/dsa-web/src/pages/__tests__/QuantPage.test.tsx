import { fireEvent, render, screen } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import QuantPage from '../QuantPage';

const { mockGet, mockPost } = vi.hoisted(() => ({
  mockGet: vi.fn(),
  mockPost: vi.fn(),
}));

vi.mock('../../api/index', () => ({
  default: {
    get: mockGet,
    post: mockPost,
  },
}));

describe('QuantPage (Phase 5 UI)', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockGet.mockImplementation((url: string) => {
      // 使用与 FastAPI 后端完全一致的真实 snake_case JSON，确保 toCamelCase 转换被真实测试
      if (url === '/api/v1/quant/registry/summary') {
        return Promise.resolve({
          data: {
            db_path: '/tmp/quant.db',
            total_factors: 445,
            screening_eligible_count: 4,
            profile_only_count: 158,
            alpha158_policy: 'Alpha158 强制仅画像，不进选股。',
            by_status: { passed: 7, failed: 400 },
            by_source: [
              { source: 'vibe_qlib158', total: 154, ic_passed: 3, ic_failed: 151, missing_columns: 0, errors: 0, screening_eligible: 3 },
              { source: 'dsa_alpha158', total: 158, ic_passed: 3, ic_failed: 155, missing_columns: 0, errors: 0, screening_eligible: 0 },
            ],
          },
        });
      }
      if (url === '/api/v1/quant/data/manifest') {
        return Promise.resolve({
          data: {
            db_path: '/tmp/quant.db',
            tables: ['data_manifest', 'decision_ledger', 'factor_registry', 'factor_values', 'rl_models', 'validation_runs'],
            datasets: [
              {
                dataset_id: 'sp500_daily_3y',
                name: 'S&P 500 3年日线 OHLCV',
                kind: 'daily_ohlcv',
                path: 'data/us_daily/sp500_daily_3y.parquet',
                file_size_bytes: 15_000_000,
                row_count: 376258,
                ticker_count: 503,
                date_start: '2023-11-27',
                date_end: '2026-11-27',
                dirty_dates: ['2026-11-30'],
              },
            ],
          },
        });
      }
      if (url === '/api/v1/quant/validation/methodology') {
        return Promise.resolve({
          data: {
            version: '1.1.0',
            phase: 'phase_1_validation_methodology',
            one_day_validation_default_view: 'position_only',
            one_day_validation_note: '1 日验证默认采用仅持仓口径。',
            vectorbt_policy: {
              engine: 'vectorbt',
              role: 'screening_only',
              can_pass_validation_gate_alone: false,
              note: 'VectorBT 仅初筛，不得单独放行。',
            },
            required_gates: [
              { id: 'nautilus_event_driven_verification', name: 'Nautilus 风格事件驱动撮合复核', source: 'NautilusTrader', default_thresholds: {} },
            ],
          },
        });
      }
      if (url === '/api/v1/quant/rl/status') {
        return Promise.resolve({
          data: {
            torch_version: '2.15.0',
            gymnasium_version: '1.4.0',
            stable_baselines3_version: '2.9.2',
            finrl_installed: true,
            finrl_x_repo_present: true,
            supported_algorithms: ['PPO', 'A2C', 'DDPG', 'TD3'],
            registered_models_count: 1,
            execution_policy: {
              auto_trading_enabled: false,
              paper_dry_run_only: true,
              live_orders_blocked: true,
              note: '严禁自动交易，仅限 Alpaca Paper Dry-Run。',
            },
          },
        });
      }
      if (url === '/api/v1/quant/rl/models') {
        return Promise.resolve({
          data: {
            total: 1,
            models: [
              {
                model_id: 'finrl_sb3_ppo_5stocks_seed42',
                framework: 'finrl_sb3_and_finrl_x',
                algorithm: 'PPO',
                universe: 'AAPL,MSFT,NVDA,AMZN,META',
                status: 'paper_dry_run',
                train_start: '2023-11-27',
                train_end: '2026-01-02',
                eval_metrics: { oos_total_return: 0.0594, oos_sharpe_ann: 0.406 },
              },
            ],
          },
        });
      }
      if (url === '/api/v1/quant/ledger') {
        return Promise.resolve({
          data: {
            total: 1,
            chain_verification: {
              valid: true,
              checked_count: 1,
              broken_seq_id: null,
              reason: '哈希链完整',
              head_hash: 'a49a6184248080fa8bd559fe85f009c8',
            },
            items: [
              {
                seq_id: 1,
                decision_id: 'dec_test1',
                event_type: 'debate',
                ticker: 'AAPL',
                action: 'BUY_CANDIDATE',
                prev_hash: 'GENESIS',
                entry_hash: 'a49a6184248080fa8bd559fe85f009c8',
                created_at: '2026-12-01T23:46:34Z',
              },
            ],
          },
        });
      }
      if (url === '/api/v1/quant/governance/kill-switch') {
        return Promise.resolve({
          data: {
            engaged: false,
            reason: '',
            actor: '',
            updated_at: null,
            state_path: '/tmp/QUANT_KILL_SWITCH.json',
          },
        });
      }
      if (url === '/api/v1/quant/registry/factors') {
        return Promise.resolve({
          data: {
            total: 2,
            items: [
              {
                factor_id: 'qlib158_std60',
                name: 'Qlib158 STD60',
                source: 'vibe_qlib158',
                family: 'qlib158',
                role: 'candidate_signal',
                ic_status: 'passed',
                screening_eligible: true,
                rank_ic_mean: 0.0292,
                rank_ic_nw_tstat: 2.22,
                top_minus_bottom_mean: 0.0056,
                note: '通过',
              },
              {
                factor_id: 'dsa_alpha158_std60',
                name: 'DSA Alpha158 STD60',
                source: 'dsa_alpha158',
                family: 'alpha158',
                role: 'profile_only',
                ic_status: 'passed',
                screening_eligible: false,
                rank_ic_mean: 0.0278,
                rank_ic_nw_tstat: 2.18,
                top_minus_bottom_mean: 0.005,
                note: '仅画像',
              },
            ],
          },
        });
      }
      if (url.startsWith('/api/v1/quant/data/daily/')) {
        return Promise.resolve({
          data: {
            ticker: 'AAPL',
            resample: '1D',
            count: 2,
            bars: [
              { timestamp: '2026-11-26', ticker: 'AAPL', open: 220, high: 225, low: 219, close: 224, volume: 1000000 },
              { timestamp: '2026-11-27', ticker: 'AAPL', open: 224, high: 227, low: 223, close: 226, volume: 1200000 },
            ],
          },
        });
      }
      return Promise.resolve({ data: {} });
    });

    mockPost.mockResolvedValue({
      data: {
        engaged: true,
        reason: '测试熔断',
        actor: 'web_user',
        updatedAt: '2026-12-01T23:55:00Z',
        statePath: '/tmp/QUANT_KILL_SWITCH.json',
      },
    });
  });

  it('renders all six quant subpages (总览/数据/因子/验证/强化学习/账本) and lightweight-charts K-line', async () => {
    render(
      <MemoryRouter initialEntries={['/quant']}>
        <QuantPage />
      </MemoryRouter>,
    );

    // 1. 总览
    expect(await screen.findByTestId('quant-tab-overview')).toBeInTheDocument();
    expect(await screen.findByText('445')).toBeInTheDocument();
    expect(screen.getByText('Alpha158 强制仅画像，不进选股。')).toBeInTheDocument();
    expect(await screen.findByTestId('quant-daily-as-of')).toHaveTextContent('2026-11-27');

    // 2. 数据 + lightweight-charts K 线
    fireEvent.click(screen.getByRole('tab', { name: '数据' }));
    expect(await screen.findByTestId('quant-tab-data')).toBeInTheDocument();
    expect(screen.getByText('sp500_daily_3y')).toBeInTheDocument();
    expect(screen.getByText('2026-11-30')).toBeInTheDocument();
    expect(await screen.findByTestId('lightweight-kline-card')).toBeInTheDocument();

    // 3. 因子
    fireEvent.click(screen.getByRole('tab', { name: '因子' }));
    expect(await screen.findByTestId('quant-tab-factors')).toBeInTheDocument();
    expect(await screen.findByText('qlib158_std60')).toBeInTheDocument();
    expect(screen.getByText('dsa_alpha158_std60')).toBeInTheDocument();

    // 4. 验证
    fireEvent.click(screen.getByRole('tab', { name: '验证' }));
    expect(await screen.findByTestId('quant-tab-validation')).toBeInTheDocument();
    expect(screen.getByText('Nautilus 风格事件驱动撮合复核')).toBeInTheDocument();

    // 5. 强化学习
    fireEvent.click(screen.getByRole('tab', { name: '强化学习' }));
    expect(await screen.findByTestId('quant-tab-rl')).toBeInTheDocument();
    expect(screen.getByText('finrl_sb3_ppo_5stocks_seed42')).toBeInTheDocument();

    // 6. 账本 & Kill Switch
    fireEvent.click(screen.getByRole('tab', { name: '账本' }));
    expect(await screen.findByTestId('quant-tab-ledger')).toBeInTheDocument();
    expect(screen.getByText('BUY_CANDIDATE')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: '开启总开关熔断' }));
    expect(await screen.findByText(/已熔断/)).toBeInTheDocument();
  });
});
