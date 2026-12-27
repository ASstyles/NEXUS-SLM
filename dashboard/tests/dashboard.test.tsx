import assert from 'node:assert/strict';
import { afterEach, beforeEach, describe, it } from 'node:test';
import fs from 'node:fs';
import path from 'node:path';
import React from 'react';
import { renderToString } from 'react-dom/server';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import Dashboard from '../pages/index';
import App from '../pages/_app';
import {
  buildProxyRequestHeaders,
  resolveBackendTargetUrl,
} from '../lib/backendProxy';

describe('NEXUS-SLM Dashboard Functional Regression Suite', () => {
  const originalFetch = globalThis.fetch;
  const originalConsoleError = console.error;
  const originalEnvBackend = process.env.API_BACKEND_URL;
  let consoleErrors: string[] = [];

  beforeEach(() => {
    consoleErrors = [];
    console.error = (...args: unknown[]) => {
      consoleErrors.push(args.map(String).join(' '));
    };
  });

  afterEach(() => {
    cleanup();
    globalThis.fetch = originalFetch;
    console.error = originalConsoleError;
    if (originalEnvBackend === undefined) {
      delete process.env.API_BACKEND_URL;
    } else {
      process.env.API_BACKEND_URL = originalEnvBackend;
    }
  });

  it('server-side renders cleanly under React 19 without errors', () => {
    const html = renderToString(React.createElement(Dashboard));
    assert.ok(html.includes('NEXUS-SLM'));
    assert.ok(html.includes('Overview'));
    assert.ok(html.includes('Analyze'));
    assert.ok(html.includes('Benchmark'));
    assert.ok(html.includes('Model Registry'));
    assert.equal(consoleErrors.length, 0, `Unexpected console.error: ${consoleErrors.join('; ')}`);
  });

  it('renders custom _app wrapper with Dashboard page cleanly', () => {
    const DummyRouter = {} as never;
    const html = renderToString(
      React.createElement(App, {
        Component: Dashboard,
        pageProps: {},
        router: DummyRouter,
      }),
    );
    assert.ok(html.includes('NEXUS-SLM'));
    assert.equal(consoleErrors.length, 0);
  });

  it('resolves runtime API_BACKEND_URL proxy targets cleanly without build-time lock-in', () => {
    const configPath = path.resolve(process.cwd(), 'next.config.js');
    delete require.cache[require.resolve(configPath)];
    // eslint-disable-next-line @typescript-eslint/no-require-imports
    const cfg = require(configPath) as {
      reactStrictMode: boolean;
      turbopack?: { root: string };
      rewrites?: unknown;
    };
    assert.equal(cfg.reactStrictMode, true);
    assert.ok(cfg.turbopack?.root);
    assert.equal(cfg.rewrites, undefined);

    const resolved = resolveBackendTargetUrl(
      '/api/backend/model/rollback?target_version=nexus-qlora-v1',
      { API_BACKEND_URL: 'http://nexus-api:8000///' },
    );
    assert.equal(
      resolved.toString(),
      'http://nexus-api:8000/model/rollback?target_version=nexus-qlora-v1',
    );

    const rootTarget = resolveBackendTargetUrl('/api/backend', {
      API_BACKEND_URL: 'http://127.0.0.1:9001',
    });
    assert.equal(rootTarget.toString(), 'http://127.0.0.1:9001/');

    assert.throws(
      () => resolveBackendTargetUrl('/api/backend/../etc/passwd', {}),
      /Invalid backend proxy path/,
    );
    assert.throws(
      () => resolveBackendTargetUrl('/api/backend/%2e%2e/etc/passwd', {}),
      /Invalid backend proxy path/,
    );

    const forwarded = buildProxyRequestHeaders({
      host: 'localhost:3000',
      authorization: 'Bearer secret',
      'content-type': 'application/json',
      connection: 'keep-alive',
    });
    assert.deepEqual(forwarded, {
      authorization: 'Bearer secret',
      'content-type': 'application/json',
    });
  });

  it('shows initial loading indicator and surfaces API offline errors properly', async () => {
    const rejectors: Array<(reason?: unknown) => void> = [];
    globalThis.fetch = (() =>
      new Promise((_, reject) => {
        rejectors.push(reject);
      })) as typeof fetch;

    render(React.createElement(Dashboard));
    assert.ok(screen.getByText(/Connecting to API/i));
    assert.ok(screen.getByRole('status'));

    for (const reject of rejectors) {
      reject(new Error('ECONNREFUSED'));
    }

    await waitFor(() => {
      assert.ok(screen.getByText(/API Offline \/ Reconnecting/i));
      const alerts = screen.getAllByRole('alert');
      assert.ok(alerts.some((el) => /Backend Connectivity Notice/i.test(el.textContent || '')));
    });

    assert.equal(consoleErrors.length, 0, `Unexpected React console errors: ${consoleErrors.join('; ')}`);
  });

  it('navigates across all 7 tabs and sub-tabs without crashing or React errors', async () => {
    globalThis.fetch = (async () =>
      new Response(JSON.stringify({ detail: 'Service unavailable' }), {
        status: 503,
        headers: { 'Content-Type': 'application/json' },
      })) as typeof fetch;

    render(React.createElement(Dashboard));

    await waitFor(() => {
      assert.ok(screen.getByRole('alert'));
    });

    const tabs = [
      'Analyze',
      'Benchmark',
      'Experiments',
      'Error Analysis',
      'Model Registry',
      'Monitoring',
      'Overview',
    ];
    for (const label of tabs) {
      fireEvent.click(screen.getByRole('tab', { name: new RegExp(label, 'i') }));
    }

    fireEvent.click(screen.getByRole('tab', { name: /Analyze/i }));
    const textarea = screen.getByLabelText(/Customer support ticket text/i) as HTMLTextAreaElement;
    assert.ok(textarea.value.length > 0);
    fireEvent.click(screen.getByRole('button', { name: /Hindi Devanagari \(10\)/i }));
    fireEvent.click(screen.getByRole('button', { name: /Hindi Fraud Alert/i }));
    assert.ok(textarea.value.includes('धोखाधड़ी'));
    fireEvent.click(screen.getByRole('button', { name: /English \(10\)/i }));
    fireEvent.click(screen.getByRole('button', { name: /EN Fraud Urgent/i }));
    assert.ok(textarea.value.includes('Unauthorized charges'));

    fireEvent.click(screen.getByRole('tab', { name: /Benchmark/i }));
    for (const sub of ['Quantization', 'Latency & Throughput', 'Cost Analysis', 'Model Comparison']) {
      fireEvent.click(screen.getByRole('button', { name: new RegExp(sub, 'i') }));
    }

    fireEvent.click(screen.getByRole('tab', { name: /Experiments/i }));
    for (const sub of ['Group A: Scaling', 'Group B: LoRA Rank', 'Group C: Hyperparams', 'Scorecard & Selection', 'Leaderboard']) {
      fireEvent.click(screen.getByRole('button', { name: new RegExp(sub, 'i') }));
    }

    fireEvent.click(screen.getByRole('tab', { name: /Overview/i }));
    assert.ok(screen.getByText(/Verified Dataset Artifact/i));
    assert.ok(screen.getAllByText(/Unavailable/i).length >= 3);
    assert.ok(screen.getByText(/Human Eval V2/i));
    assert.ok(screen.getByText(/Shadow Pilot/i));
    assert.equal(document.querySelectorAll('img[src*="/artifacts/"]').length, 0, 'No broken /artifacts/ images may remain');

    assert.equal(consoleErrors.length, 0, `Unexpected React console errors: ${consoleErrors.join('; ')}`);
  });

  it('verifies public favicon asset and responsive stylesheet rules exist', () => {
    const faviconPath = path.resolve(process.cwd(), 'public', 'favicon.ico');
    assert.ok(fs.existsSync(faviconPath), 'dashboard/public/favicon.ico must exist');
    assert.ok(fs.statSync(faviconPath).size > 0);

    const cssPath = path.resolve(process.cwd(), 'styles', 'globals.css');
    const css = fs.readFileSync(cssPath, 'utf-8');
    assert.ok(css.includes('@media (max-width: 900px)'));
    assert.ok(css.includes('@media (max-width: 768px)'));
    assert.ok(css.includes('.grid-analyze'));
  });
});
