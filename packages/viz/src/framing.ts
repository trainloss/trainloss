import { MathUtils, Vector3, type Box3 } from 'three';

/**
 * The camera distance from the center of `box`, along `direction`, at which all eight
 * corners of the box are inside the view. Since a perspective view keeps convex shapes
 * convex, everything inside the box is then in view too.
 */
export function fitDistance(
  box: Box3,
  direction: Vector3,
  up: Vector3,
  fovDegrees: number,
  aspect: number,
): number {
  const toward = direction.clone().normalize();
  const forward = toward.clone().negate();
  const right = new Vector3().crossVectors(forward, up).normalize();
  const screenUp = new Vector3().crossVectors(right, forward);
  const tanVertical = Math.tan(MathUtils.degToRad(fovDegrees) / 2);
  const tanHorizontal = tanVertical * aspect;
  const center = box.getCenter(new Vector3());
  const corner = new Vector3();
  let distance = 0;
  for (let i = 0; i < 8; i += 1) {
    corner
      .set(
        i & 1 ? box.max.x : box.min.x,
        i & 2 ? box.max.y : box.min.y,
        i & 4 ? box.max.z : box.min.z,
      )
      .sub(center);
    // A corner nearer the camera needs the camera further back to stay in view.
    const nearer = corner.dot(toward);
    distance = Math.max(
      distance,
      nearer + Math.abs(corner.dot(right)) / tanHorizontal,
      nearer + Math.abs(corner.dot(screenUp)) / tanVertical,
    );
  }
  return distance;
}
