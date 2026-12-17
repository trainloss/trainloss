import { Box3, PerspectiveCamera, Vector3 } from 'three';
import { describe, expect, it } from 'vitest';
import { fitDistance } from './framing';

function projectCorners(box: Box3, direction: Vector3, fov: number, aspect: number) {
  const camera = new PerspectiveCamera(fov, aspect, 0.01, 1000);
  const center = box.getCenter(new Vector3());
  const distance = fitDistance(box, direction, camera.up, fov, aspect);
  camera.position.copy(center).addScaledVector(direction.clone().normalize(), distance);
  camera.lookAt(center);
  camera.updateMatrixWorld();
  const corners: Vector3[] = [];
  for (let i = 0; i < 8; i += 1) {
    corners.push(
      new Vector3(
        i & 1 ? box.max.x : box.min.x,
        i & 2 ? box.max.y : box.min.y,
        i & 4 ? box.max.z : box.min.z,
      ).project(camera),
    );
  }
  return corners;
}

describe('fitDistance', () => {
  const box = new Box3(new Vector3(-3.6, -6, -3.8), new Vector3(0, 1.7, 3.8));

  it('keeps every corner inside the view and touches an edge', () => {
    for (const aspect of [0.6, 1, 1.8]) {
      const corners = projectCorners(box, new Vector3(-1, 0.32, 0.42), 40, aspect);
      const extent = Math.max(...corners.flatMap((p) => [Math.abs(p.x), Math.abs(p.y)]));
      expect(extent).toBeLessThanOrEqual(1 + 1e-9);
      expect(extent).toBeGreaterThan(0.999);
    }
  });

  it('fits a cube seen face on at the textbook distance', () => {
    const cube = new Box3(new Vector3(-1, -1, -1), new Vector3(1, 1, 1));
    const distance = fitDistance(cube, new Vector3(0, 0, 1), new Vector3(0, 1, 0), 90, 1);
    // The near face is 1 in front of the center and needs 1 more at 90 degrees.
    expect(distance).toBeCloseTo(2);
  });
});
