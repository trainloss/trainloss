import { describe, expect, it } from 'vitest';
import { FAMILY_SPECS } from './fixtures';
import { createParams, lessonLoss, smallShape, type Lesson } from './model';
import { Tape } from './tensor';

const LESSON: Lesson = [{ ids: [0, 1, 2, 3, 1], targets: [1, 2, 3, 1, 4] }];
const MASKED: Lesson = [
  { ids: [0, 5, 2, 3, 1], targets: [null, 1, null, null, null] },
  { ids: [0, 1, 2, 5, 1], targets: [null, null, null, 3, null] },
];

describe('the small model’s gradients', () => {
  for (const [family, spec] of Object.entries(FAMILY_SPECS)) {
    it(`match finite differences for ${family}`, () => {
      const shape = { ...smallShape(spec, 4, 6, 5), layers: 2, windows: [null, 3] };
      const lesson = shape.causal ? LESSON : MASKED;
      const params = createParams(shape, 7);
      // Moves the norms and biases off their starting values, so their gradients count.
      for (let i = 0; i < params.values.length; i += 1)
        params.values[i]! += 0.05 * Math.sin(i * 1.7);
      params.grads.fill(0);
      const tape = new Tape();
      tape.backward(lessonLoss(tape, shape, params, lesson).loss);
      const lossAt = () => lessonLoss(null, shape, params, lesson).loss.data[0]!;
      const step = 1e-5;
      let checked = 0;
      for (let i = 0; i < params.values.length; i += 3) {
        const saved = params.values[i]!;
        params.values[i] = saved + step;
        const up = lossAt();
        params.values[i] = saved - step;
        const down = lossAt();
        params.values[i] = saved;
        const numeric = (up - down) / (2 * step);
        expect(params.grads[i]!).toBeCloseTo(numeric, 5);
        checked += 1;
      }
      expect(checked).toBeGreaterThan(50);
    });
  }
});
