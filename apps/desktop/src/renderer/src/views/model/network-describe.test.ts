import { analyzeNetwork, NETWORK_LANDMARKS, networkFromTensors } from '@trainloss/models';
import { describe, expect, it } from 'vitest';
import {
  layerCountRows,
  moduleRows,
  networkLayerRows,
  networkTargetName,
} from './network-describe';

const analysisOf = (id: string) =>
  analyzeNetwork(NETWORK_LANDMARKS.find((model) => model.id === id)!.network);

const rowsAsObject = (rows: [string, string][]) => Object.fromEntries(rows);

describe('layerCountRows', () => {
  it('counts weight layers the way the papers name the networks', () => {
    expect(layerCountRows(analysisOf('resnet-50'))).toEqual([['Weight layers', '50']]);
    expect(layerCountRows(analysisOf('vgg-16'))).toEqual([['Weight layers', '16']]);
    expect(layerCountRows(analysisOf('alexnet'))).toEqual([['Weight layers', '8']]);
    expect(layerCountRows(analysisOf('lenet-5'))).toEqual([['Weight layers', '7']]);
  });

  it('gives the depth of each stack for sequence models', () => {
    expect(layerCountRows(analysisOf('transformer'))).toEqual([
      ['Encoder', '6 layers'],
      ['Decoder', '6 layers'],
    ]);
  });
});

describe('networkLayerRows', () => {
  it('describes a partly connected convolution', () => {
    const c3 = analysisOf('lenet-5').layers.find((entry) => entry.layer.name === 'C3')!;
    expect(rowsAsObject(networkLayerRows(c3, null))).toMatchObject({
      Type: 'Convolution',
      Input: '6 maps of 14 × 14',
      Output: '16 maps of 10 × 10',
      Kernel: '5 × 5',
      'Each filter reads': '3 to 6 maps',
      Parameters: '1,516',
      Connections: '151,600',
    });
  });

  it('describes one block of a residual stage', () => {
    const stage = analysisOf('resnet-50').layers.find((entry) => entry.layer.name === 'conv3_x')!;
    expect(networkTargetName(stage, 0)).toBe('conv3_x, block 1 of 4');
    const first = rowsAsObject(networkLayerRows(stage, 0));
    expect(first['Shortcut']).toBe('1 × 1 convolution, stride 2');
    expect(first['Block parameters']).toBe('379,392');
    expect(rowsAsObject(networkLayerRows(stage, 1))['Shortcut']).toBe('Identity');
  });
});

describe('moduleRows', () => {
  it('describes a module read from a checkpoint', () => {
    const network = networkFromTensors([
      { name: 'features.0.weight', dtype: 'F32', shape: [64, 3, 3, 3] },
      { name: 'features.0.bias', dtype: 'F32', shape: [64] },
    ]);
    expect(rowsAsObject(moduleRows(network.modules[0]!))).toMatchObject({
      Type: 'Convolution',
      Kernel: '3 × 3',
      Channels: '3 in, 64 out',
      Parameters: '1,792',
    });
  });
});
