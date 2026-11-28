import type React from 'react';
import { useState, useEffect, useCallback, useRef } from 'react';
import type { ParsedApiError } from '../../api/error';
import { getParsedApiError } from '../../api/error';
import { ApiErrorAlert, Card } from '../common';
import { DashboardPanelHeader, DashboardStateBlock } from '../dashboard';
import { historyApi } from '../../api/history';
import type { NewsIntelItem, ReportLanguage } from '../../types/analysis';
import { getReportText, normalizeReportLanguage } from '../../utils/reportLanguage';

interface ReportNewsProps {
  recordId?: number;  // 分析历史记录主键 ID
  limit?: number;
  language?: ReportLanguage;
}

const NEWS_SOURCE_TEXT = {
  zh: {
    sourceLabel: '已关联资讯',
    sourceHint: '这里只显示已关联的来源。模型对盈利、估值等的判断请看完整分析报告。',
    reload: '重新读取',
    showAll: '展开全部资讯',
    showLess: '收起资讯',
    emptyTitle: '本次报告未关联新闻',
    emptyDescription: '可重新分析以检索新闻。这里的「重新读取」只重载已关联的资讯。',
    unknownDate: '发布日期未知',
  },
  en: {
    sourceLabel: 'Linked sources',
    sourceHint: 'This panel shows linked sources. See the full report for the model’s assessment of earnings and valuation.',
    reload: 'Reload saved news',
    showAll: 'Show all sources',
    showLess: 'Show fewer sources',
    emptyTitle: 'No news linked to this report',
    emptyDescription: 'Run a new analysis to search for news. Reloading only checks linked sources.',
    unknownDate: 'Publication date unknown',
  },
  ko: {
    sourceLabel: '연결된 출처',
    sourceHint: '연결된 출처만 표시합니다. 수익과 밸류에이션에 대한 모델 판단은 전체 보고서에서 확인하세요.',
    reload: '저장된 뉴스 다시 읽기',
    showAll: '모든 출처 보기',
    showLess: '출처 접기',
    emptyTitle: '이 보고서에 연결된 뉴스 없음',
    emptyDescription: '뉴스를 검색하려면 분석을 다시 실행하세요. 다시 읽기는 연결된 출처만 확인합니다.',
    unknownDate: '게시일 미확인',
  },
} as const;

/**
 * 资讯区组件 - 终端风格
 */
export const ReportNews: React.FC<ReportNewsProps> = ({ recordId, limit = 8, language = 'zh' }) => {
  const reportLanguage = normalizeReportLanguage(language);
  const text = getReportText(reportLanguage);
  const sourceText = NEWS_SOURCE_TEXT[reportLanguage];
  const [isLoading, setIsLoading] = useState(false);
  const [showAll, setShowAll] = useState(false);
  const [items, setItems] = useState<NewsIntelItem[]>([]);
  const [error, setError] = useState<ParsedApiError | null>(null);
  const requestIdRef = useRef(0);

  const fetchNews = useCallback(async () => {
    if (!recordId) return;
    const requestId = requestIdRef.current + 1;
    requestIdRef.current = requestId;
    setIsLoading(true);
    setError(null);

    try {
      const response = await historyApi.getNews(recordId, limit);
      if (requestIdRef.current !== requestId) return;
      setItems(response.items || []);
    } catch (err) {
      if (requestIdRef.current !== requestId) return;
      setError(getParsedApiError(err));
    } finally {
      if (requestIdRef.current === requestId) {
        setIsLoading(false);
      }
    }
  }, [recordId, limit]);

  useEffect(() => {
    requestIdRef.current += 1;
    setItems([]);
    setShowAll(false);
    setError(null);
    setIsLoading(false);

    if (recordId) {
      void fetchNews();
    }

    return () => {
      requestIdRef.current += 1;
    };
  }, [recordId, fetchNews]);

  if (!recordId) {
    return null;
  }

  return (
    <Card variant="bordered" padding="md" className="home-panel-card">
      <DashboardPanelHeader
        eyebrow={text.newsFeed}
        title={text.relatedNews}
        actions={(
          <div className="flex items-center gap-2">
            {isLoading ? (
              <div className="home-spinner h-3.5 w-3.5 animate-spin border-2" aria-hidden="true" />
            ) : null}
            <span className="home-accent-chip px-2 py-0.5 text-xs text-muted-text">
              {sourceText.sourceLabel}
            </span>
            <button
              type="button"
              onClick={() => void fetchNews()}
              className="home-accent-link text-xs"
              aria-label={sourceText.reload}
              disabled={isLoading}
            >
              {sourceText.reload}
            </button>
          </div>
        )}
      />
      <p className="mb-3 text-xs leading-5 text-muted-text">
        {sourceText.sourceHint}
      </p>

      {error && !isLoading && (
        <ApiErrorAlert
          error={error}
          actionLabel={text.retry}
          onAction={() => void fetchNews()}
          dismissLabel={text.dismiss}
        />
      )}

      {isLoading && !error && (
        <DashboardStateBlock
          compact
          loading
          title={text.loadingNews}
        />
      )}

      {!isLoading && !error && items.length === 0 && (
        <DashboardStateBlock
          compact
          title={sourceText.emptyTitle}
          description={sourceText.emptyDescription}
          icon={(
            <svg className="h-4 w-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5} d="M19 14l-7-7m0 0l-7 7m7-7v18" />
            </svg>
          )}
        />
      )}

      {!isLoading && !error && items.length > 0 && (
        <div className="space-y-2 text-left">
          {(showAll ? items : items.slice(0, 4)).map((item, index) => (
            <div
              key={`${item.title}-${index}`}
              className="home-subpanel home-news-item group px-3 py-2.5"
            >
              <div className="flex items-start justify-between gap-3">
                <div className="flex-1 min-w-0 text-left">
                  <p className="home-news-title text-sm font-medium leading-5 text-foreground text-left">
                    {item.title}
                  </p>
                  <p className="mt-1 text-xs text-muted-text">
                    {item.source ? `${item.source} · ` : ''}{item.publishedDate || sourceText.unknownDate}
                  </p>
                  {item.snippet && (
                    <p className="home-news-snippet mt-2 text-sm leading-6 text-secondary-text text-left overflow-hidden [display:-webkit-box] [-webkit-line-clamp:2] [-webkit-box-orient:vertical]">
                      {item.snippet}
                    </p>
                  )}
                </div>
                {item.url && (
                  <a
                    href={item.url}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="home-accent-pill-link shrink-0 whitespace-nowrap px-2.5 py-1 text-xs"
                    aria-label={text.openLink}
                  >
                    {text.openLink}
                    <svg className="w-3.5 h-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                      <path
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        strokeWidth={2}
                        d="M14 3h7m0 0v7m0-7L10 14"
                      />
                    </svg>
                  </a>
                )}
              </div>
            </div>
          ))}
          {items.length > 4 && (
            <button
              type="button"
              aria-expanded={showAll}
              className="home-accent-link px-2 py-1.5 text-sm"
              onClick={() => setShowAll((current) => !current)}
            >
              {showAll ? sourceText.showLess : `${sourceText.showAll}（${items.length}）`}
            </button>
          )}
        </div>
      )}
    </Card>
  );
};
