import { RotateCw } from 'lucide-react';
import { Button } from '../components/common';
import { useUiLanguage } from '../contexts/UiLanguageContext';

type LauncherApi = {
  restartBackend?: () => void;
};

type LauncherWindow = Window & {
  dsaLauncher?: LauncherApi;
};

function getLauncherApi(): LauncherApi | undefined {
  if (typeof window === 'undefined') {
    return undefined;
  }
  return (window as LauncherWindow).dsaLauncher;
}

/**
 * Restart button for the personal macOS launcher (apps/dsa-mac-launcher).
 * Renders nothing in a normal browser, where the launcher bridge is absent.
 * The launcher reloads the page itself once the backend is healthy again.
 */
export function LauncherRestartButton({ className }: { className?: string }) {
  const { t } = useUiLanguage();
  const api = getLauncherApi();
  if (!api?.restartBackend) {
    return null;
  }
  return (
    <Button
      type="button"
      variant="secondary"
      size="md"
      title={t('home.restartBackendHint')}
      onClick={() => api.restartBackend?.()}
      className={className}
    >
      <RotateCw className="h-4 w-4" aria-hidden="true" />
      {t('home.restartBackend')}
    </Button>
  );
}
