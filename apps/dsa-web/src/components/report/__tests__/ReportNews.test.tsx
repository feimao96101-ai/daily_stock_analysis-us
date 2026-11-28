import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { historyApi } from '../../../api/history';
import { ReportNews } from '../ReportNews';

vi.mock('../../../api/history', () => ({
  historyApi: {
    getNews: vi.fn(),
  },
}));

describe('ReportNews', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it('renders news items and refreshes with preserved subpanel styling', async () => {
    vi.mocked(historyApi.getNews).mockResolvedValue({
      total: 1,
      items: [
        {
          title: '茅台发布最新经营数据',
          snippet: '公司披露季度经营情况，市场关注度提升。',
          url: 'https://example.com/news',
          source: 'Example News',
          publishedDate: '2026-11-25',
        },
      ],
    });

    const { container } = render(<ReportNews recordId={1} />);

    expect(await screen.findByText('茅台发布最新经营数据')).toBeInTheDocument();
    expect(screen.getByRole('link', { name: '跳转' })).toHaveAttribute('href', 'https://example.com/news');
    expect(screen.getByText('已关联资讯')).toBeVisible();
    expect(screen.getByText('Example News · 2026-11-25')).toBeVisible();
    expect(screen.getByText('这里只显示已关联的来源。模型对盈利、估值等的判断请看完整分析报告。')).toBeVisible();
    expect(container.querySelector('.home-panel-card')).toBeTruthy();
    expect(container.querySelector('.home-subpanel')).toBeTruthy();

    fireEvent.click(screen.getByRole('button', { name: '重新读取' }));

    await waitFor(() => {
      expect(historyApi.getNews).toHaveBeenCalledTimes(2);
    });
  });

  it('keeps longer lists compact until the user expands them', async () => {
    vi.mocked(historyApi.getNews).mockResolvedValue({
      total: 5,
      items: Array.from({ length: 5 }, (_, index) => ({
        title: `来源 ${index + 1}`,
        snippet: '',
        url: '',
      })),
    });

    render(<ReportNews recordId={1} />);
    expect(await screen.findByText('来源 4')).toBeVisible();
    expect(screen.queryByText('来源 5')).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: '展开全部资讯（5）' }));
    expect(screen.getByText('来源 5')).toBeVisible();
    fireEvent.click(screen.getByRole('button', { name: '收起资讯' }));
    expect(screen.queryByText('来源 5')).not.toBeInTheDocument();
  });

  it('renders the empty state when no news exists', async () => {
    vi.mocked(historyApi.getNews).mockResolvedValue({
      total: 0,
      items: [],
    });

    render(<ReportNews recordId={1} />);

    expect(await screen.findByText('本次报告未关联新闻')).toBeInTheDocument();
    expect(screen.getByText('可重新分析以检索新闻。这里的「重新读取」只重载已关联的资讯。')).toBeInTheDocument();
  });

  it('localizes the empty state description for english reports', async () => {
    vi.mocked(historyApi.getNews).mockResolvedValue({
      total: 0,
      items: [],
    });

    render(<ReportNews recordId={1} language="en" />);

    expect(await screen.findByText('No news linked to this report')).toBeInTheDocument();
    expect(screen.getByText('Run a new analysis to search for news. Reloading only checks linked sources.')).toBeInTheDocument();
    expect(screen.getByText('Linked sources')).toBeVisible();
  });

  it('renders the error state and supports retry', async () => {
    vi.mocked(historyApi.getNews)
      .mockRejectedValueOnce(new Error('network failed'))
      .mockResolvedValueOnce({
        total: 1,
        items: [
          {
            title: '重试成功',
            snippet: '第二次请求成功返回。',
            url: 'https://example.com/retry',
          },
        ],
      });

    render(<ReportNews recordId={1} />);

    expect(await screen.findByRole('alert')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: '重试' }));

    expect(await screen.findByText('重试成功')).toBeInTheDocument();
  });

  it('ignores stale resolved news responses after switching recordId', async () => {
    let resolveFirst!: (value: { total: number; items: Array<{ title: string; snippet: string; url: string }> }) => void;
    let resolveSecond!: (value: { total: number; items: Array<{ title: string; snippet: string; url: string }> }) => void;

    vi.mocked(historyApi.getNews)
      .mockImplementationOnce(
        () =>
          new Promise((resolve) => {
            resolveFirst = resolve;
          }),
      )
      .mockImplementationOnce(
        () =>
          new Promise((resolve) => {
            resolveSecond = resolve;
          }),
      );

    const { rerender } = render(<ReportNews recordId={1} />);
    rerender(<ReportNews recordId={2} />);

    resolveSecond({
      total: 1,
      items: [{ title: '当前报告新闻B', snippet: 'B内容', url: 'https://example.com/b' }],
    });
    expect(await screen.findByText('当前报告新闻B')).toBeInTheDocument();

    resolveFirst({
      total: 1,
      items: [{ title: '过期报告新闻A', snippet: 'A内容', url: 'https://example.com/a' }],
    });

    await waitFor(() => {
      expect(screen.getByText('当前报告新闻B')).toBeInTheDocument();
      expect(screen.queryByText('过期报告新闻A')).not.toBeInTheDocument();
    });
  });

  it('ignores stale rejected news requests after switching recordId', async () => {
    let rejectFirst!: (reason?: unknown) => void;

    vi.mocked(historyApi.getNews)
      .mockImplementationOnce(
        () =>
          new Promise((_, reject) => {
            rejectFirst = reject;
          }),
      )
      .mockResolvedValueOnce({
        total: 1,
        items: [{ title: '正常新闻B', snippet: 'B内容', url: 'https://example.com/b' }],
      });

    const { rerender } = render(<ReportNews recordId={1} />);
    rerender(<ReportNews recordId={2} />);

    expect(await screen.findByText('正常新闻B')).toBeInTheDocument();

    rejectFirst(new Error('stale request failed'));

    await waitFor(() => {
      expect(screen.getByText('正常新闻B')).toBeInTheDocument();
      expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    });
  });
});
