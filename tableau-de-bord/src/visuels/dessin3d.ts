// Dessin des scènes 3D : surfaces éclairées, plans transparents, points, sol gradué.
// Tous les éléments sont triés ensemble par profondeur (algorithme du peintre).

import { alpha, css, type Palette } from "./couleurs";
import { projeter, type Camera } from "./espace3d";

export interface Element3D {
  prof: number;
  dessiner: (ctx: CanvasRenderingContext2D) => void;
}

type Vec3 = [number, number, number];

const LUMIERE: Vec3 = (() => {
  const v: Vec3 = [-0.45, -0.55, 0.8];
  const n = Math.hypot(...v);
  return [v[0] / n, v[1] / n, v[2] / n];
})();

/**
 * Surface z = hauteurs[i][j] sur la grille [-1, 1]² (i suit y, j suit x), en quadrilatères éclairés.
 * `couleur(niveau)` reçoit la hauteur ramenée dans [0, 1].
 */
export function elementsSurface(
  hauteurs: number[][],
  cam: Camera,
  l: number,
  h: number,
  couleur: (niveau: number) => [number, number, number],
  options: { opacite?: number; contour?: string } = {},
): Element3D[] {
  const n = hauteurs.length;
  if (n < 2) return [];
  const pos = (k: number) => -1 + (2 * k) / (n - 1);
  const pas = 2 / (n - 1);
  const z = (i: number, j: number) => hauteurs[i]?.[j] ?? 0;
  const points = hauteurs.map((ligne, i) => ligne.map((_, j) => projeter([pos(j), pos(i), z(i, j)], cam, l, h)));
  let zmin = Infinity;
  let zmax = -Infinity;
  for (const ligne of hauteurs) for (const v of ligne) (zmin = Math.min(zmin, v)), (zmax = Math.max(zmax, v));
  const etendue = zmax - zmin || 1;
  const opacite = options.opacite ?? 1;
  const elements: Element3D[] = [];
  for (let i = 0; i + 1 < n; i++) {
    for (let j = 0; j + 1 < n; j++) {
      const a = points[i]?.[j];
      const b = points[i]?.[j + 1];
      const c = points[i + 1]?.[j + 1];
      const d = points[i + 1]?.[j];
      if (!a || !b || !c || !d) continue;
      const moyenne = (z(i, j) + z(i, j + 1) + z(i + 1, j + 1) + z(i + 1, j)) / 4;
      // Normale par différences finies sur le quadrilatère.
      const dzdx = (z(i, j + 1) + z(i + 1, j + 1) - z(i, j) - z(i + 1, j)) / (2 * pas);
      const dzdy = (z(i + 1, j) + z(i + 1, j + 1) - z(i, j) - z(i, j + 1)) / (2 * pas);
      const nn = Math.hypot(dzdx, dzdy, 1);
      const eclairage = 0.62 + 0.38 * Math.max(0, (-dzdx * LUMIERE[0] - dzdy * LUMIERE[1] + LUMIERE[2]) / nn);
      const [r, g, bl] = couleur((moyenne - zmin) / etendue);
      const remplissage = css([r * eclairage, g * eclairage, bl * eclairage], opacite);
      elements.push({
        prof: (a.prof + b.prof + c.prof + d.prof) / 4,
        dessiner: (ctx) => {
          ctx.beginPath();
          ctx.moveTo(a.x, a.y);
          ctx.lineTo(b.x, b.y);
          ctx.lineTo(c.x, c.y);
          ctx.lineTo(d.x, d.y);
          ctx.closePath();
          ctx.fillStyle = remplissage;
          ctx.fill();
          ctx.strokeStyle = options.contour ?? remplissage;
          ctx.lineWidth = options.contour ? 0.6 : 0.8;
          ctx.stroke();
        },
      });
    }
  }
  return elements;
}

/** Plan horizontal z = cste, découpé en petits carreaux pour se mêler correctement à la surface. */
export function elementsPlan(z: number, cam: Camera, l: number, h: number, couleur: string, opacite: number, n = 10): Element3D[] {
  const elements: Element3D[] = [];
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      const x0 = -1 + (2 * j) / n;
      const y0 = -1 + (2 * i) / n;
      const x1 = x0 + 2 / n;
      const y1 = y0 + 2 / n;
      const coins = [
        projeter([x0, y0, z], cam, l, h),
        projeter([x1, y0, z], cam, l, h),
        projeter([x1, y1, z], cam, l, h),
        projeter([x0, y1, z], cam, l, h),
      ];
      elements.push({
        prof: coins.reduce((s, c) => s + c.prof, 0) / 4 + 0.001,
        dessiner: (ctx) => {
          ctx.beginPath();
          coins.forEach((c, k) => (k === 0 ? ctx.moveTo(c.x, c.y) : ctx.lineTo(c.x, c.y)));
          ctx.closePath();
          ctx.fillStyle = alpha(couleur, opacite);
          ctx.fill();
        },
      });
    }
  }
  return elements;
}

/** Bille avec reflet, et sa tige verticale jusqu'au sol si demandé. */
export function elementBille(
  position: Vec3,
  cam: Camera,
  l: number,
  h: number,
  rayon: number,
  couleur: string,
  options: { contour?: string; tigeJusqua?: number; tige?: string } = {},
): Element3D[] {
  const centre = projeter(position, cam, l, h);
  const elements: Element3D[] = [];
  if (options.tigeJusqua !== undefined) {
    const pied = projeter([position[0], position[1], options.tigeJusqua], cam, l, h);
    elements.push({
      prof: (centre.prof + pied.prof) / 2 - 0.01,
      dessiner: (ctx) => {
        ctx.save();
        ctx.setLineDash([3, 3]);
        ctx.strokeStyle = options.tige ?? couleur;
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(centre.x, centre.y);
        ctx.lineTo(pied.x, pied.y);
        ctx.stroke();
        ctx.restore();
      },
    });
  }
  elements.push({
    prof: centre.prof + 0.02,
    dessiner: (ctx) => {
      const r = rayon * (6 / (6 - centre.prof));
      const degrade = ctx.createRadialGradient(centre.x - r * 0.35, centre.y - r * 0.35, r * 0.1, centre.x, centre.y, r);
      degrade.addColorStop(0, "rgba(255,255,255,0.85)");
      degrade.addColorStop(0.35, couleur);
      degrade.addColorStop(1, couleur);
      ctx.beginPath();
      ctx.arc(centre.x, centre.y, r, 0, 2 * Math.PI);
      ctx.fillStyle = degrade;
      ctx.fill();
      if (options.contour) {
        ctx.lineWidth = 1.5;
        ctx.strokeStyle = options.contour;
        ctx.stroke();
      }
    },
  });
  return elements;
}

/** Ligne brisée 3D (trajectoire), découpée en segments pour le tri par profondeur. */
export function elementsChemin(points: Vec3[], cam: Camera, l: number, h: number, couleur: string, epaisseur = 2.5): Element3D[] {
  const proj = points.map((pt) => projeter(pt, cam, l, h));
  const elements: Element3D[] = [];
  for (let k = 0; k + 1 < proj.length; k++) {
    const a = proj[k];
    const b = proj[k + 1];
    if (!a || !b) continue;
    elements.push({
      prof: Math.max(a.prof, b.prof) + 0.03,
      dessiner: (ctx) => {
        ctx.strokeStyle = couleur;
        ctx.lineWidth = epaisseur;
        ctx.lineCap = "round";
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.stroke();
      },
    });
  }
  return elements;
}

/** Sol gradué sous la scène, avec le nom des axes. Dessiné avant tout le reste. */
export function dessinerSol(
  ctx: CanvasRenderingContext2D,
  cam: Camera,
  l: number,
  h: number,
  p: Palette,
  z: number,
  axes: { x: string; y: string; z?: string },
) {
  ctx.save();
  ctx.lineWidth = 1;
  for (let k = 0; k <= 8; k++) {
    const t = -1 + k / 4;
    const a = projeter([t, -1, z], cam, l, h);
    const b = projeter([t, 1, z], cam, l, h);
    const c = projeter([-1, t, z], cam, l, h);
    const d = projeter([1, t, z], cam, l, h);
    ctx.strokeStyle = alpha(p.texteDoux, k === 0 || k === 8 ? 0.45 : 0.14);
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.moveTo(c.x, c.y);
    ctx.lineTo(d.x, d.y);
    ctx.stroke();
  }
  ctx.fillStyle = p.texteDoux;
  ctx.font = "italic 13px Inter, system-ui, sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  const ex = projeter([1.22, -1, z], cam, l, h);
  const ey = projeter([-1, 1.22, z], cam, l, h);
  ctx.fillText(axes.x, ex.x, ex.y);
  ctx.fillText(axes.y, ey.x, ey.y);
  if (axes.z) {
    const base = projeter([-1, -1, z], cam, l, h);
    const haut = projeter([-1, -1, 1], cam, l, h);
    ctx.strokeStyle = alpha(p.texteDoux, 0.45);
    ctx.beginPath();
    ctx.moveTo(base.x, base.y);
    ctx.lineTo(haut.x, haut.y);
    ctx.stroke();
    ctx.fillText(axes.z, haut.x, haut.y - 10);
  }
  ctx.restore();
}

export function dessinerElements(ctx: CanvasRenderingContext2D, elements: Element3D[]) {
  elements.sort((a, b) => a.prof - b.prof);
  for (const e of elements) e.dessiner(ctx);
}
