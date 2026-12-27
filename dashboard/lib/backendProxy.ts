import type { NextApiRequest, NextApiResponse } from 'next';

const HOP_BY_HOP_REQUEST_HEADERS = new Set([
  'connection',
  'content-length',
  'host',
  'keep-alive',
  'proxy-authenticate',
  'proxy-authorization',
  'te',
  'trailers',
  'transfer-encoding',
  'upgrade',
]);

const HOP_BY_HOP_RESPONSE_HEADERS = new Set([
  'connection',
  'content-encoding',
  'content-length',
  'keep-alive',
  'proxy-authenticate',
  'proxy-authorization',
  'te',
  'trailers',
  'transfer-encoding',
  'upgrade',
]);

const API_PROXY_PREFIX = '/api/backend';
const UPSTREAM_TIMEOUT_MS = 60_000;
const MAX_PROXY_BODY_BYTES = 1_048_576;

class ProxyPayloadTooLargeError extends Error {
  constructor() {
    super('Proxy request body exceeds 1 MiB limit');
    this.name = 'ProxyPayloadTooLargeError';
  }
}

export function getApiBackendBaseUrl(
  env: Record<string, string | undefined> = process.env,
): string {
  const raw = (env.API_BACKEND_URL || 'http://localhost:8000').trim().replace(/\/+$/, '');
  return raw || 'http://localhost:8000';
}

export function resolveBackendTargetUrl(
  rawReqUrl: string | undefined,
  env: Record<string, string | undefined> = process.env,
): URL {
  const baseRaw = getApiBackendBaseUrl(env);
  const baseUrl = new URL(baseRaw.endsWith('/') ? baseRaw : `${baseRaw}/`);

  const rawInput = (rawReqUrl || API_PROXY_PREFIX).split('#')[0];
  const queryIndex = rawInput.indexOf('?');
  const rawPathname = queryIndex === -1 ? rawInput : rawInput.slice(0, queryIndex);
  const rawSearch = queryIndex === -1 ? '' : rawInput.slice(queryIndex);

  if (
    rawPathname !== API_PROXY_PREFIX &&
    !rawPathname.startsWith(`${API_PROXY_PREFIX}/`)
  ) {
    throw new Error('Invalid backend proxy path');
  }

  const rawSubPath = rawPathname.slice(API_PROXY_PREFIX.length);
  const segments = rawSubPath.split('/').filter(Boolean);
  for (const seg of segments) {
    let decoded = seg;
    try {
      decoded = decodeURIComponent(seg);
    } catch {
      throw new Error('Invalid backend proxy path encoding');
    }
    if (
      seg === '..' ||
      seg === '.' ||
      decoded === '..' ||
      decoded === '.' ||
      decoded.includes('/') ||
      decoded.includes('\\')
    ) {
      throw new Error('Invalid backend proxy path segment');
    }
  }

  const relativePath = rawSubPath.replace(/^\/+/, '');
  const targetUrl = new URL(`${relativePath}${rawSearch}`, baseUrl);
  if (targetUrl.origin !== baseUrl.origin || !targetUrl.pathname.startsWith(baseUrl.pathname)) {
    throw new Error('Blocked cross-origin backend proxy target');
  }
  return targetUrl;
}

export function buildProxyRequestHeaders(
  rawHeaders: NextApiRequest['headers'],
): Record<string, string> {
  const forwarded: Record<string, string> = {};
  for (const [key, value] of Object.entries(rawHeaders)) {
    const lower = key.toLowerCase();
    if (HOP_BY_HOP_REQUEST_HEADERS.has(lower) || value === undefined) {
      continue;
    }
    forwarded[lower] = Array.isArray(value) ? value.join(', ') : value;
  }
  return forwarded;
}

async function readRawBody(req: NextApiRequest): Promise<ArrayBuffer | undefined> {
  const method = (req.method || 'GET').toUpperCase();
  if (method === 'GET' || method === 'HEAD') {
    return undefined;
  }
  const chunks: Buffer[] = [];
  let totalBytes = 0;
  for await (const chunk of req) {
    const buf = typeof chunk === 'string' ? Buffer.from(chunk) : chunk;
    totalBytes += buf.length;
    if (totalBytes > MAX_PROXY_BODY_BYTES) {
      throw new ProxyPayloadTooLargeError();
    }
    chunks.push(buf);
  }
  const combined = Buffer.concat(chunks);
  if (combined.length === 0) {
    return undefined;
  }
  return combined.buffer.slice(combined.byteOffset, combined.byteOffset + combined.byteLength) as ArrayBuffer;
}

export async function proxyBackendRequest(
  req: NextApiRequest,
  res: NextApiResponse,
): Promise<void> {
  let targetUrl: URL;
  try {
    targetUrl = resolveBackendTargetUrl(req.url);
  } catch (err) {
    const message = err instanceof Error ? err.message : 'Invalid proxy target';
    res.status(400).json({ detail: message, error_code: 'INVALID_PROXY_PATH' });
    return;
  }

  const headers = buildProxyRequestHeaders(req.headers);
  let body: ArrayBuffer | undefined;
  try {
    body = await readRawBody(req);
  } catch (err) {
    if (err instanceof ProxyPayloadTooLargeError) {
      res.status(413).json({ detail: err.message, error_code: 'PAYLOAD_TOO_LARGE' });
      return;
    }
    throw err;
  }

  try {
    const upstream = await fetch(targetUrl, {
      method: req.method || 'GET',
      headers,
      body,
      redirect: 'manual',
      signal: AbortSignal.timeout(UPSTREAM_TIMEOUT_MS),
    });

    upstream.headers.forEach((value, key) => {
      if (!HOP_BY_HOP_RESPONSE_HEADERS.has(key.toLowerCase())) {
        res.setHeader(key, value);
      }
    });

    const payload = Buffer.from(await upstream.arrayBuffer());
    res.status(upstream.status).send(payload);
  } catch (err) {
    const isTimeout = err instanceof Error && err.name === 'TimeoutError';
    res.status(isTimeout ? 504 : 502).json({
      detail: isTimeout ? 'Backend request timed out' : 'Backend API unavailable',
      error_code: isTimeout ? 'BACKEND_TIMEOUT' : 'BACKEND_UNAVAILABLE',
    });
  }
}
