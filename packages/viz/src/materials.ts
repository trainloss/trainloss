import {
  AdditiveBlending,
  Color,
  CustomBlending,
  DoubleSide,
  OneFactor,
  OneMinusSrcAlphaFactor,
  LineBasicMaterial,
  ShaderMaterial,
  type ColorRepresentation,
} from 'three';

export const PALETTE = {
  query: new Color(0x6fd3ff),
  kv: new Color(0x63f5c8),
  mlp: new Color(0xffb45e),
  stream: new Color(0xdff4ff),
  norm: new Color(0xb9e8ff),
  embedding: new Color(0x9db8ff),
  grid: new Color(0x2d6f8f),
  negative: new Color(0xff8a5c),
  positive: new Color(0x6fd3ff),
};

/**
 * Premultiplied "over" blending. Nearer elements partly cover farther ones, so many
 * overlapping layers glow without adding up to white the way additive blending does.
 */
const OVER = {
  blending: CustomBlending,
  blendSrc: OneFactor,
  blendDst: OneMinusSrcAlphaFactor,
  blendSrcAlpha: OneFactor,
  blendDstAlpha: OneMinusSrcAlphaFactor,
} as const;

/**
 * Translucent panels with crisp one-pixel edges, drawn as instances. Each instance has
 * a color and an emphasis: -1 dimmed, 0 normal, 1 hovered, 2 selected. From -2 to -3 it
 * fades from dimmed to gone.
 */
export function panelMaterial(opacity = 1): ShaderMaterial {
  return new ShaderMaterial({
    uniforms: { uOpacity: { value: opacity } },
    vertexShader: /* glsl */ `
      attribute float emphasis;
      varying vec2 vUv;
      varying vec3 vColor;
      varying float vEmphasis;
      void main() {
        vUv = uv;
        #ifdef USE_INSTANCING_COLOR
          vColor = instanceColor;
        #else
          vColor = vec3(1.0);
        #endif
        vEmphasis = emphasis;
        gl_Position = projectionMatrix * modelViewMatrix * instanceMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uOpacity;
      varying vec2 vUv;
      varying vec3 vColor;
      varying float vEmphasis;
      void main() {
        vec2 distanceToEdge = min(vUv, 1.0 - vUv) / max(fwidth(vUv), vec2(1e-5));
        float edge = 1.0 - clamp(min(distanceToEdge.x, distanceToEdge.y) / 1.25, 0.0, 1.0);
        // Below -2 an element fades out entirely, as far as -3: hidden while a part of
        // the model is shown alone.
        float dim = vEmphasis < -1.5
          ? 0.16 * clamp(vEmphasis + 3.0, 0.0, 1.0)
          : (vEmphasis < -0.5 ? 0.16 : 1.0);
        float boost = vEmphasis > 1.5 ? 2.4 : (vEmphasis > 0.5 ? 1.7 : 1.0);
        float alpha = (0.06 + 0.75 * edge) * dim * uOpacity;
        // Custom shaders skip three's output conversion, so convert to the canvas color space here.
        vec3 color = linearToOutputTexel(vec4(vColor * boost, 1.0)).rgb;
        gl_FragColor = vec4(color * alpha, alpha);
      }
    `,
    transparent: true,
    depthWrite: false,
    ...OVER,
    side: DoubleSide,
  });
}

/** Soft round points whose size shrinks with distance. */
export function pointsMaterial(pixelRatio: number, opacity = 1): ShaderMaterial {
  return new ShaderMaterial({
    uniforms: {
      uOpacity: { value: opacity },
      uScale: { value: 220 * pixelRatio },
    },
    vertexShader: /* glsl */ `
      attribute float size;
      attribute float emphasis;
      attribute vec3 color;
      uniform float uScale;
      varying vec3 vColor;
      varying float vEmphasis;
      void main() {
        vColor = color;
        vEmphasis = emphasis;
        vec4 viewPosition = modelViewMatrix * vec4(position, 1.0);
        float boost = emphasis > 0.5 ? 1.6 : 1.0;
        gl_PointSize = max(1.5, size * boost * uScale / -viewPosition.z);
        gl_Position = projectionMatrix * viewPosition;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uOpacity;
      varying vec3 vColor;
      varying float vEmphasis;
      void main() {
        float radius = length(gl_PointCoord - 0.5);
        float alpha = smoothstep(0.5, 0.05, radius);
        float dim = vEmphasis < -1.5
          ? 0.15 * clamp(vEmphasis + 3.0, 0.0, 1.0)
          : (vEmphasis < -0.5 ? 0.15 : 1.0);
        float boost = vEmphasis > 0.5 ? 1.8 : 1.0;
        float a = alpha * dim * uOpacity;
        vec3 color = linearToOutputTexel(vec4(vColor * boost, 1.0)).rgb;
        gl_FragColor = vec4(color * a, a);
      }
    `,
    transparent: true,
    depthWrite: false,
    ...OVER,
  });
}

/** A glass tube that glows at its silhouette. */
export function beamMaterial(color: ColorRepresentation, opacity = 1): ShaderMaterial {
  return new ShaderMaterial({
    uniforms: { uColor: { value: new Color(color) }, uOpacity: { value: opacity } },
    vertexShader: /* glsl */ `
      varying vec3 vNormal;
      varying vec3 vView;
      void main() {
        vec4 viewPosition = modelViewMatrix * vec4(position, 1.0);
        vNormal = normalize(normalMatrix * normal);
        vView = normalize(-viewPosition.xyz);
        gl_Position = projectionMatrix * viewPosition;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uColor;
      uniform float uOpacity;
      varying vec3 vNormal;
      varying vec3 vView;
      void main() {
        float rim = pow(1.0 - abs(dot(vNormal, vView)), 3.0);
        gl_FragColor = vec4(linearToOutputTexel(vec4(uColor, 1.0)).rgb, (0.05 + 0.8 * rim) * uOpacity);
      }
    `,
    transparent: true,
    depthWrite: false,
    blending: AdditiveBlending,
  });
}

export function lineMaterial(color: ColorRepresentation, opacity: number): LineBasicMaterial {
  return new LineBasicMaterial({
    color,
    transparent: true,
    opacity,
    depthWrite: false,
    blending: AdditiveBlending,
    fog: false,
  });
}
