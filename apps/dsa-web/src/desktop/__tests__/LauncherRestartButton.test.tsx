import { fireEvent, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { LauncherRestartButton } from '../LauncherRestartButton';

type LauncherWindow = Window & { dsaLauncher?: { restartBackend?: () => void } };

describe('LauncherRestartButton', () => {
  afterEach(() => {
    delete (window as LauncherWindow).dsaLauncher;
  });

  it('renders nothing outside the desktop launcher', () => {
    const { container } = render(<LauncherRestartButton />);
    expect(container).toBeEmptyDOMElement();
  });

  it('asks the launcher to restart the backend when clicked', () => {
    const restartBackend = vi.fn();
    (window as LauncherWindow).dsaLauncher = { restartBackend };
    render(<LauncherRestartButton />);
    fireEvent.click(screen.getByRole('button', { name: /重启后端|Restart backend/ }));
    expect(restartBackend).toHaveBeenCalledTimes(1);
  });
});
