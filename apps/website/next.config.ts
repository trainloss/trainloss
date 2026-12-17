import type { NextConfig } from 'next';

const config: NextConfig = {
  // A static site: `next build` writes HTML files to out/.
  output: 'export',
  trailingSlash: true,
  images: { unoptimized: true },
  reactStrictMode: true,
};

export default config;
