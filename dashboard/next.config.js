/** @type {import('next').NextConfig} */
const apiBackendUrl = (process.env.API_BACKEND_URL || 'http://localhost:8000').replace(/\/+$/, '');

const nextConfig = {
  reactStrictMode: true,
  async rewrites() {
    return [
      {
        source: '/api/backend/:path*',
        destination: `${apiBackendUrl}/:path*`,
      },
    ];
  },
};

module.exports = nextConfig;
