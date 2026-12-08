// Repère 2D d'une toile : passage des coordonnées mathématiques aux pixels, axes et graduations.

import type { Palette } from "./couleurs";
import { alpha } from "./couleurs";

export interface Repere {
  xmin: number;
  xmax: number;
  ymin: number;
  ymax: number;
  /** Marges intérieures en pixels : haut, droite, bas, gauche. */
  marges: [number, number, number, number];
  largeur: number;
  hauteur: number;
}

export function creerRepere(
  largeur: number,
  hauteur: number,
  bornes: { xmin: number; xmax: number; ymin: number; ymax: number },
  marges: [number, number, number, number] = [14, 14, 28, 38],
  carre = false,
): Repere {
  const r: Repere = { ...bornes, marges, largeur, hauteur };
  if (carre) {
    // Même échelle sur les deux axes : on élargit l'intervalle trop court.
    const lu = largeur - marges[1] - marges[3];
    const hu = hauteur - marges[0] - marges[2];
    const ex = (r.xmax - r.xmin) / lu;
    const ey = (r.ymax - r.ymin) / hu;
    if (ex > ey) {
      const c = (r.ymin + r.ymax) / 2;
      const demi = (ex * hu) / 2;
      r.ymin = c - demi;
      r.ymax = c + demi;
    } else {
      const c = (r.xmin + r.xmax) / 2;
      const demi = (ey * lu) / 2;
      r.xmin = c - demi;
      r.xmax = c + demi;
    }
  }
  return r;
}

export const versPx = (r: Repere, x: number, y: number): [number, number] => [
  r.marges[3] + ((x - r.xmin) / (r.xmax - r.xmin)) * (r.largeur - r.marges[1] - r.marges[3]),
  r.marges[0] + ((r.ymax - y) / (r.ymax - r.ymin)) * (r.hauteur - r.marges[0] - r.marges[2]),
];

export const depuisPx = (r: Repere, px: number, py: number): [number, number] => [
  r.xmin + ((px - r.marges[3]) / (r.largeur - r.marges[1] - r.marges[3])) * (r.xmax - r.xmin),
  r.ymax - ((py - r.marges[0]) / (r.hauteur - r.marges[0] - r.marges[2])) * (r.ymax - r.ymin),
];

/** Pas de graduation « rond » (1, 2 ou 5 × 10^k) pour environ `cible` graduations. */
export function pasGraduation(etendue: number, cible = 5): number {
  const brut = etendue / cible;
  const puissance = 10 ** Math.floor(Math.log10(brut));
  const m = brut / puissance;
  return (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * puissance;
}

const formatGraduation = (v: number, pas: number) => {
  const chiffres = Math.max(0, -Math.floor(Math.log10(pas) + 1e-9));
  return (Math.abs(v) < pas / 1e6 ? 0 : v).toFixed(chiffres).replace(".", ",").replace("-", "−");
};

/** Quadrillage léger, axes passant par 0 s'il est visible, graduations. */
export function dessinerAxes(
  ctx: CanvasRenderingContext2D,
  r: Repere,
  p: Palette,
  options: { libelleX?: string; libelleY?: string; quadrillage?: boolean } = {},
) {
  const { quadrillage = true } = options;
  const px = pasGraduation(r.xmax - r.xmin, Math.max(3, Math.round(r.largeur / 90)));
  const py = pasGraduation(r.ymax - r.ymin, Math.max(3, Math.round(r.hauteur / 60)));
  ctx.save();
  ctx.font = "11px Inter, system-ui, sans-serif";
  ctx.lineWidth = 1;
  const [gx, hy] = versPx(r, r.xmin, r.ymin);
  const [dx, by] = versPx(r, r.xmax, r.ymax);

  for (let x = Math.ceil(r.xmin / px) * px; x <= r.xmax + 1e-9; x += px) {
    const [X] = versPx(r, x, 0);
    if (quadrillage) {
      ctx.strokeStyle = alpha(p.texteDoux, 0.12);
      ctx.beginPath();
      ctx.moveTo(X, by);
      ctx.lineTo(X, hy);
      ctx.stroke();
    }
    ctx.fillStyle = p.texteDoux;
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText(formatGraduation(x, px), X, hy + 6);
  }
  for (let y = Math.ceil(r.ymin / py) * py; y <= r.ymax + 1e-9; y += py) {
    const [, Y] = versPx(r, 0, y);
    if (quadrillage) {
      ctx.strokeStyle = alpha(p.texteDoux, 0.12);
      ctx.beginPath();
      ctx.moveTo(gx, Y);
      ctx.lineTo(dx, Y);
      ctx.stroke();
    }
    ctx.fillStyle = p.texteDoux;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(formatGraduation(y, py), gx - 6, Y);
  }

  ctx.strokeStyle = alpha(p.texteDoux, 0.55);
  if (r.ymin <= 0 && r.ymax >= 0) {
    const [, Y0] = versPx(r, 0, 0);
    ctx.beginPath();
    ctx.moveTo(gx, Y0);
    ctx.lineTo(dx, Y0);
    ctx.stroke();
  }
  if (r.xmin <= 0 && r.xmax >= 0) {
    const [X0] = versPx(r, 0, 0);
    ctx.beginPath();
    ctx.moveTo(X0, by);
    ctx.lineTo(X0, hy);
    ctx.stroke();
  }

  ctx.fillStyle = p.texteDoux;
  ctx.font = "italic 12px Inter, system-ui, sans-serif";
  if (options.libelleX) {
    ctx.textAlign = "right";
    ctx.textBaseline = "bottom";
    ctx.fillText(options.libelleX, dx, hy - 4);
  }
  if (options.libelleY) {
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText(options.libelleY, gx + 6, by + 2);
  }
  ctx.restore();
}

/** Trace une courbe y = f(x) sur tout le repère, en coupant aux valeurs non finies ou hors cadre. */
export function tracerCourbe(ctx: CanvasRenderingContext2D, r: Repere, f: (x: number) => number, couleur: string, epaisseur = 2.2, tirets: number[] = []) {
  const n = Math.max(80, Math.round(r.largeur));
  ctx.save();
  ctx.beginPath();
  ctx.rect(r.marges[3], r.marges[0], r.largeur - r.marges[1] - r.marges[3], r.hauteur - r.marges[0] - r.marges[2]);
  ctx.clip();
  ctx.strokeStyle = couleur;
  ctx.lineWidth = epaisseur;
  ctx.lineJoin = "round";
  ctx.setLineDash(tirets);
  ctx.beginPath();
  let leve = true;
  const marge = (r.ymax - r.ymin) * 2;
  for (let k = 0; k <= n; k++) {
    const x = r.xmin + ((r.xmax - r.xmin) * k) / n;
    const y = f(x);
    if (!Number.isFinite(y) || y > r.ymax + marge || y < r.ymin - marge) {
      leve = true;
      continue;
    }
    const [X, Y] = versPx(r, x, y);
    if (leve) ctx.moveTo(X, Y);
    else ctx.lineTo(X, Y);
    leve = false;
  }
  ctx.stroke();
  ctx.restore();
}

export function disque(ctx: CanvasRenderingContext2D, x: number, y: number, rayon: number, remplissage: string, contour?: string, epaisseur = 2) {
  ctx.beginPath();
  ctx.arc(x, y, rayon, 0, 2 * Math.PI);
  ctx.fillStyle = remplissage;
  ctx.fill();
  if (contour) {
    ctx.lineWidth = epaisseur;
    ctx.strokeStyle = contour;
    ctx.stroke();
  }
}

let toileChamp: HTMLCanvasElement | null = null;

/**
 * Peint un champ de couleurs sur la zone utile du repère : f(x, y) donne [r, g, b] en coordonnées
 * mathématiques. Calculé en basse résolution puis agrandi avec lissage (rapide et doux).
 */
export function peindreChamp(ctx: CanvasRenderingContext2D, r: Repere, f: (x: number, y: number) => [number, number, number], resolution = 5) {
  const l0 = r.marges[3];
  const h0 = r.marges[0];
  const lu = r.largeur - r.marges[1] - r.marges[3];
  const hu = r.hauteur - r.marges[0] - r.marges[2];
  const nx = Math.max(2, Math.ceil(lu / resolution));
  const ny = Math.max(2, Math.ceil(hu / resolution));
  toileChamp ??= document.createElement("canvas");
  if (toileChamp.width !== nx || toileChamp.height !== ny) {
    toileChamp.width = nx;
    toileChamp.height = ny;
  }
  const c = toileChamp.getContext("2d");
  if (!c) return;
  const image = c.createImageData(nx, ny);
  for (let j = 0; j < ny; j++) {
    const y = r.ymax - ((j + 0.5) / ny) * (r.ymax - r.ymin);
    for (let i = 0; i < nx; i++) {
      const x = r.xmin + ((i + 0.5) / nx) * (r.xmax - r.xmin);
      const [R, G, B] = f(x, y);
      const k = 4 * (j * nx + i);
      image.data[k] = R;
      image.data[k + 1] = G;
      image.data[k + 2] = B;
      image.data[k + 3] = 255;
    }
  }
  c.putImageData(image, 0, 0);
  ctx.save();
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(toileChamp, l0, h0, lu, hu);
  ctx.restore();
}

/** Flèche de (x1, y1) à (x2, y2) en pixels. */
export function fleche(ctx: CanvasRenderingContext2D, x1: number, y1: number, x2: number, y2: number, couleur: string, epaisseur = 2.5) {
  const angle = Math.atan2(y2 - y1, x2 - x1);
  const t = 9 + epaisseur * 1.5;
  ctx.save();
  ctx.strokeStyle = couleur;
  ctx.fillStyle = couleur;
  ctx.lineWidth = epaisseur;
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2 - Math.cos(angle) * t * 0.6, y2 - Math.sin(angle) * t * 0.6);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(x2, y2);
  ctx.lineTo(x2 - t * Math.cos(angle - 0.4), y2 - t * Math.sin(angle - 0.4));
  ctx.lineTo(x2 - t * Math.cos(angle + 0.4), y2 - t * Math.sin(angle + 0.4));
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

/** Droite a x + b y + c = 0 tracée dans la zone utile du repère. */
export function tracerDroite(ctx: CanvasRenderingContext2D, r: Repere, a: number, b: number, c: number, couleur: string, epaisseur = 2.5, tirets: number[] = []) {
  const points: [number, number][] = [];
  if (Math.abs(b) > 1e-9) {
    points.push([r.xmin, -(a * r.xmin + c) / b], [r.xmax, -(a * r.xmax + c) / b]);
  } else if (Math.abs(a) > 1e-9) {
    points.push([-c / a, r.ymin], [-c / a, r.ymax]);
  } else {
    return;
  }
  const [p, q] = points;
  if (!p || !q) return;
  ctx.save();
  ctx.beginPath();
  ctx.rect(r.marges[3], r.marges[0], r.largeur - r.marges[1] - r.marges[3], r.hauteur - r.marges[0] - r.marges[2]);
  ctx.clip();
  ctx.strokeStyle = couleur;
  ctx.lineWidth = epaisseur;
  ctx.setLineDash(tirets);
  ctx.beginPath();
  ctx.moveTo(...versPx(r, p[0], p[1]));
  ctx.lineTo(...versPx(r, q[0], q[1]));
  ctx.stroke();
  ctx.restore();
}

/** Points d'un jeu de données : bleu pour la classe 0, orange pour la classe 1. */
export function dessinerPoints(
  ctx: CanvasRenderingContext2D,
  r: Repere,
  p: Palette,
  x: [number, number][],
  y: number[],
  options: { rayon?: number; erreurs?: boolean[]; surligne?: number } = {},
) {
  const rayon = options.rayon ?? 7;
  x.forEach((pt, i) => {
    const [X, Y] = versPx(r, pt[0], pt[1]);
    const couleur = y[i] === 1 ? p.classe1 : p.classe0;
    if (options.surligne === i) disque(ctx, X, Y, rayon + 7, alpha(p.accent, 0.25));
    // Contour clair : le point se détache sur toutes les couleurs du plan, en clair comme en sombre.
    disque(ctx, X, Y, rayon, couleur, p.sombre ? "rgba(255, 255, 255, 0.92)" : p.surface, Math.max(1.3, rayon * 0.28));
    if (options.erreurs?.[i]) {
      ctx.save();
      ctx.strokeStyle = p.danger;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(X, Y, rayon + 4, 0, 2 * Math.PI);
      ctx.stroke();
      ctx.restore();
    }
  });
}

/**
 * Ligne de niveau f(x, y) = niveau (algorithme des carrés marchants sur une grille n × n),
 * tracée en segments fins sur la zone utile du repère.
 */
export function tracerNiveau(ctx: CanvasRenderingContext2D, r: Repere, f: (x: number, y: number) => number, niveau: number, couleur: string, epaisseur = 2, n = 90) {
  const xs = Array.from({ length: n + 1 }, (_, i) => r.xmin + ((r.xmax - r.xmin) * i) / n);
  const ys = Array.from({ length: n + 1 }, (_, j) => r.ymin + ((r.ymax - r.ymin) * j) / n);
  const v = ys.map((y) => xs.map((x) => f(x, y) - niveau));
  const val = (i: number, j: number) => v[j]?.[i] ?? 0;
  // Point de passage sur l'arête entre deux sommets, par interpolation linéaire.
  const coupe = (x1: number, y1: number, a: number, x2: number, y2: number, b: number): [number, number] => {
    const t = a === b ? 0.5 : a / (a - b);
    return versPx(r, x1 + (x2 - x1) * t, y1 + (y2 - y1) * t);
  };
  ctx.save();
  ctx.strokeStyle = couleur;
  ctx.lineWidth = epaisseur;
  ctx.lineCap = "round";
  ctx.beginPath();
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      const x0 = xs[i] ?? 0;
      const x1 = xs[i + 1] ?? 0;
      const y0 = ys[j] ?? 0;
      const y1 = ys[j + 1] ?? 0;
      const a = val(i, j);
      const b = val(i + 1, j);
      const c = val(i + 1, j + 1);
      const d = val(i, j + 1);
      const points: [number, number][] = [];
      if (a < 0 !== b < 0) points.push(coupe(x0, y0, a, x1, y0, b));
      if (b < 0 !== c < 0) points.push(coupe(x1, y0, b, x1, y1, c));
      if (c < 0 !== d < 0) points.push(coupe(x1, y1, c, x0, y1, d));
      if (d < 0 !== a < 0) points.push(coupe(x0, y1, d, x0, y0, a));
      // 2 points : un segment ; 4 points (cas ambigu du col) : deux segments.
      for (let k = 0; k + 1 < points.length; k += 2) {
        const p = points[k];
        const q = points[k + 1];
        if (!p || !q) continue;
        ctx.moveTo(p[0], p[1]);
        ctx.lineTo(q[0], q[1]);
      }
    }
  }
  ctx.stroke();
  ctx.restore();
}
