/** @type {import('next').NextConfig} */
// Runtime `/api/backend/*` proxying lives in `pages/api/backend/[[...path]].ts`
// so `API_BACKEND_URL` is resolved per request instead of baked at build time.
const nextConfig = {
  reactStrictMode: true,
  turbopack: {
    root: __dirname,
  },
};

module.exports = nextConfig;
