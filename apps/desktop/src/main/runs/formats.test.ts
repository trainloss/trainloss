import { describe, expect, it } from 'vitest';
import {
  latestCheckpoint,
  numericFields,
  parseCsv,
  parseJsonLines,
  parseTrainerState,
} from './formats';

describe('numericFields', () => {
  it('keeps finite numbers and flattens nested objects', () => {
    expect(
      numericFields({ step: 3, loss: 2.5, tag: 'a', nan: Number.NaN, train: { lr: 1e-4 } }),
    ).toEqual({ step: 3, loss: 2.5, 'train/lr': 1e-4 });
  });
});

describe('parseJsonLines', () => {
  it('reads complete lines and leaves a partial line for later', () => {
    const chunk = Buffer.from(
      '{"step": 1, "loss": 3}\nnot json\n{"step": 2, "loss": 2.9}\n{"step": 3',
    );
    const { rows, consumed } = parseJsonLines(chunk);
    expect(rows).toEqual([
      { step: 1, loss: 3 },
      { step: 2, loss: 2.9 },
    ]);
    expect(chunk.subarray(consumed).toString()).toBe('{"step": 3');
  });

  it('consumes nothing without a newline', () => {
    expect(parseJsonLines(Buffer.from('{"step": 1}')).consumed).toBe(0);
  });
});

describe('parseCsv', () => {
  it('reads rows with empty cells', () => {
    const chunk = Buffer.from('0,10,2.5,\n0,20,,2.7\n0,3');
    const { rows, consumed } = parseCsv('epoch,step,train_loss,val_loss', chunk);
    expect(rows).toEqual([
      { epoch: 0, step: 10, train_loss: 2.5 },
      { epoch: 0, step: 20, val_loss: 2.7 },
    ]);
    expect(consumed).toBe(chunk.length - 3);
  });
});

describe('parseTrainerState', () => {
  it('reads training and evaluation entries from log_history', () => {
    const text = JSON.stringify({
      global_step: 20,
      log_history: [
        { epoch: 0.5, grad_norm: 1.2, learning_rate: 5e-5, loss: 2.4, step: 10 },
        { epoch: 1, eval_loss: 2.2, eval_runtime: 3.1, step: 20 },
      ],
    });
    expect(parseTrainerState(text)).toEqual([
      { epoch: 0.5, grad_norm: 1.2, learning_rate: 5e-5, loss: 2.4, step: 10 },
      { epoch: 1, eval_loss: 2.2, eval_runtime: 3.1, step: 20 },
    ]);
  });
});

describe('latestCheckpoint', () => {
  it('compares step numbers, not names', () => {
    expect(latestCheckpoint(['checkpoint-500', 'checkpoint-1500', 'checkpoint-1000', 'logs'])).toBe(
      'checkpoint-1500',
    );
    expect(latestCheckpoint(['runs'])).toBeNull();
  });
});
