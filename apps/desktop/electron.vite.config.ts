import { createReadStream, readdirSync, readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import react from '@vitejs/plugin-react';
import { defineConfig } from 'electron-vite';
import type { Plugin } from 'vite';

const fromHere = (path: string) => fileURLToPath(new URL(path, import.meta.url));

/**
 * pdf.js's data files, which the PDF viewer loads by URL from pdfjs/ next to the page:
 * the decoders for scanned (JBIG2) and JPEG 2000 images, as JavaScript since the content
 * security policy allows no WebAssembly, the standard fonts a PDF may use without
 * embedding them, the character maps for CJK text and the color profiles, with their
 * licenses.
 */
function pdfjsData(): Plugin {
  const root = dirname(createRequire(import.meta.url).resolve('pdfjs-dist/package.json'));
  const keep: Record<string, (name: string) => boolean> = {
    wasm: (name) => name.endsWith('_nowasm_fallback.js') || name.startsWith('LICENSE'),
    standard_fonts: () => true,
    cmaps: () => true,
    iccs: () => true,
  };
  const files = Object.entries(keep).flatMap(([folder, wanted]) =>
    readdirSync(join(root, folder))
      .filter(wanted)
      .map((name) => `${folder}/${name}`),
  );
  return {
    name: 'trainloss-pdfjs-data',
    configureServer(server) {
      server.middlewares.use('/pdfjs/', (request, response, next) => {
        const path = decodeURIComponent((request.url ?? '').split('?')[0]!.replace(/^\//, ''));
        if (!files.includes(path)) return next();
        response.setHeader(
          'Content-Type',
          path.endsWith('.js') ? 'text/javascript' : 'application/octet-stream',
        );
        createReadStream(join(root, path)).pipe(response);
      });
    },
    generateBundle() {
      for (const path of files) {
        this.emitFile({
          type: 'asset',
          fileName: `pdfjs/${path}`,
          source: readFileSync(join(root, path)),
        });
      }
    },
  };
}

/** KaTeX names each font in three formats. Chromium takes the first, so only that one ships. */
function katexFonts(): Plugin {
  return {
    name: 'trainloss-katex-fonts',
    enforce: 'pre',
    transform(code, id) {
      if (!/[\\/]katex[\\/].*\.css$/.test(id)) return null;
      return code.replace(/,url\([^)]+\) format\("(?:woff|truetype)"\)/g, '');
    },
  };
}

/** Lists the licenses of the bundled libraries, which electron-builder puts beside the app. */
const license = { fileName: 'licenses.md' };

export default defineConfig({
  main: {
    resolve: {
      alias: { '@shared': fromHere('./src/shared') },
    },
    build: { license },
  },
  preload: {
    resolve: {
      alias: { '@shared': fromHere('./src/shared') },
    },
  },
  renderer: {
    resolve: {
      alias: {
        '@renderer': fromHere('./src/renderer/src'),
        '@shared': fromHere('./src/shared'),
      },
    },
    plugins: [react(), pdfjsData(), katexFonts()],
    build: {
      minify: true,
      license,
      // Fonts stay files: the content security policy allows fonts from the app itself,
      // not data: URLs.
      assetsInlineLimit: (file: string) =>
        /\.(woff2?|ttf|otf|eot)$/i.test(file) ? false : undefined,
    },
  },
});
