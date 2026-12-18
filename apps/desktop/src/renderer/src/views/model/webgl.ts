let webGL2: boolean | null = null;

/**
 * Whether this window can create a WebGL 2 context. Some virtual machines, remote sessions
 * and old graphics drivers cannot, and three.js throws when it tries.
 */
export function hasWebGL2(): boolean {
  if (webGL2 === null) {
    const context = document.createElement('canvas').getContext('webgl2');
    webGL2 = context !== null;
    context?.getExtension('WEBGL_lose_context')?.loseContext();
  }
  return webGL2;
}
