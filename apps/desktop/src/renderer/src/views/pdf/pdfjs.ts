// pdf.js, loaded with the viewer. The legacy build runs in Electron's Chromium without
// newer language features, and its worker is served from the app like any other file,
// which the content security policy allows.
import { getDocument, GlobalWorkerOptions, TextLayer } from 'pdfjs-dist/legacy/build/pdf.mjs';
import workerUrl from 'pdfjs-dist/legacy/build/pdf.worker.min.mjs?url';

GlobalWorkerOptions.workerSrc = workerUrl;

/** Where pdf.js finds its data files, which the build puts in pdfjs/ next to the page. */
const data = (folder: string) => new URL(`pdfjs/${folder}/`, document.baseURI).href;

/**
 * Options for every PDF opened: the decoders as JavaScript, since the content security
 * policy allows no WebAssembly, and the fonts, character maps and color profiles a PDF
 * may name without carrying them.
 */
export function pdfOptions() {
  return {
    useWasm: false,
    wasmUrl: data('wasm'),
    standardFontDataUrl: data('standard_fonts'),
    cMapUrl: data('cmaps'),
    cMapPacked: true,
    iccUrl: data('iccs'),
  };
}

export { getDocument, TextLayer };
export type { PDFDocumentProxy, PDFPageProxy, RenderTask } from 'pdfjs-dist/legacy/build/pdf.mjs';
