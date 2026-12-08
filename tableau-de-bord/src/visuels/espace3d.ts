// Projection 3D minimale pour les surfaces qu'on fait tourner (sans bibliothèque).
// Repère du monde : x vers la droite, y vers le fond, z vers le haut, scène dans [-1, 1]³.

export interface Camera {
  /** Rotation autour de l'axe vertical, en radians. */
  lacet: number;
  /** Élévation de la caméra au-dessus du plan horizontal, en radians (0 : de face, π/2 : de dessus). */
  tangage: number;
  zoom: number;
}

export interface Projete {
  x: number;
  y: number;
  /** Plus c'est grand, plus le point est proche de la caméra. */
  prof: number;
}

const DISTANCE = 6;

export function projeter([x, y, z]: [number, number, number], cam: Camera, largeur: number, hauteur: number): Projete {
  const c = Math.cos(cam.lacet);
  const s = Math.sin(cam.lacet);
  const xr = x * c - y * s;
  const yr = x * s + y * c;
  const ct = Math.cos(cam.tangage);
  const st = Math.sin(cam.tangage);
  const haut = yr * st + z * ct;
  const prof = -yr * ct + z * st;
  const f = DISTANCE / (DISTANCE - prof);
  const echelle = 0.28 * Math.min(largeur * 0.75, hauteur) * cam.zoom;
  return { x: largeur / 2 + xr * f * echelle, y: hauteur / 2 - haut * f * echelle, prof };
}

export const bornerTangage = (t: number): number => Math.min(Math.PI / 2 - 0.02, Math.max(0.05, t));
