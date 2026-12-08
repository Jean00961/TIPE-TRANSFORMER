// Calculs purs des visuels : hasard reproductible, jeux de données, perceptron, petit MLP,
// softmax, attention, élagage. Aucun accès au DOM : tout est testé dans modeles.test.ts.
// Ce code sert aux animations du site ; ce n'est pas le code NumPy du TIPE.

export type Point = [number, number];

/** Générateur pseudo-aléatoire reproductible (mulberry32). */
export function hasard(graine: number): () => number {
  let a = graine >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Tirage gaussien centré réduit (Box-Muller). */
export function gaussien(alea: () => number): number {
  const u = Math.max(alea(), 1e-12);
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * alea());
}

export const sigmoide = (z: number): number => (z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z)));
export const echelon = (z: number): number => (z >= 0 ? 1 : 0);
export const relu = (z: number): number => (z > 0 ? z : 0);

// ---------------------------------------------------------------- jeux de données

export type Porte = "ET" | "OU" | "XOR";

export interface JeuDonnees {
  x: Point[];
  y: number[];
}

export function porteLogique(porte: Porte): JeuDonnees {
  const x: Point[] = [
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1],
  ];
  const y = x.map(([a, b]) => (porte === "ET" ? a & b : porte === "OU" ? a | b : a ^ b));
  return { x, y };
}

/**
 * Nuage séparable : des points tirés dans [-1, 1]², étiquetés par une droite cachée,
 * en écartant ceux qui sont à moins de `marge` de la droite.
 */
export function nuageSeparable(n: number, marge: number, graine: number): JeuDonnees & { separatrice: [number, number, number] } {
  const alea = hasard(graine);
  const angle = alea() * 2 * Math.PI;
  const w: [number, number] = [Math.cos(angle), Math.sin(angle)];
  const b = (alea() - 0.5) * 0.6;
  const x: Point[] = [];
  const y: number[] = [];
  let essais = 0;
  while (x.length < n && essais < 100 * n) {
    essais++;
    const p: Point = [alea() * 2 - 1, alea() * 2 - 1];
    const d = w[0] * p[0] + w[1] * p[1] + b;
    if (Math.abs(d) < marge) continue;
    x.push(p);
    y.push(d > 0 ? 1 : 0);
  }
  return { x, y, separatrice: [w[0], w[1], b] };
}

export type NomJeu2D = "xor" | "cercles" | "lunes" | "spirale";

/** Jeux de données 2D non linéaires, dans [-1, 1]² environ. */
export function jeu2D(nom: NomJeu2D, n: number, graine: number): JeuDonnees {
  const alea = hasard(graine);
  const x: Point[] = [];
  const y: number[] = [];
  const bruit = () => gaussien(alea);
  for (let i = 0; i < n; i++) {
    const classe = i % 2;
    let p: Point;
    if (nom === "xor") {
      const sx = alea() < 0.5 ? -1 : 1;
      const sy = classe === 0 ? sx : -sx;
      p = [sx * (0.2 + 0.6 * alea()), sy * (0.2 + 0.6 * alea())];
    } else if (nom === "cercles") {
      const r = classe === 0 ? 0.35 + 0.08 * bruit() : 0.85 + 0.08 * bruit();
      const t = alea() * 2 * Math.PI;
      p = [r * Math.cos(t), r * Math.sin(t)];
    } else if (nom === "lunes") {
      const t = alea() * Math.PI;
      p =
        classe === 0
          ? [Math.cos(t) * 0.8 - 0.3 + 0.07 * bruit(), Math.sin(t) * 0.8 - 0.25 + 0.07 * bruit()]
          : [0.3 - Math.cos(t) * 0.8 + 0.07 * bruit(), 0.25 - Math.sin(t) * 0.8 + 0.07 * bruit()];
    } else {
      const t = alea();
      const r = 0.1 + 0.85 * t;
      const a = 3.2 * Math.PI * t + classe * Math.PI;
      p = [r * Math.cos(a) + 0.03 * bruit(), r * Math.sin(a) + 0.03 * bruit()];
    }
    x.push(p);
    y.push(classe);
  }
  return { x, y };
}

// ---------------------------------------------------------------- perceptron

export interface Droite {
  w: [number, number];
  b: number;
}

/** Une étape de la règle du perceptron sur l'exemple (x, y), y dans {0, 1}. */
export function etapePerceptron(d: Droite, x: Point, y: number, eta: number): { droite: Droite; correction: boolean } {
  const yChapeau = echelon(d.w[0] * x[0] + d.w[1] * x[1] + d.b);
  const e = y - yChapeau;
  if (e === 0) return { droite: d, correction: false };
  return {
    droite: { w: [d.w[0] + eta * e * x[0], d.w[1] + eta * e * x[1]], b: d.b + eta * e },
    correction: true,
  };
}

export const bienClasses = (d: Droite, jeu: JeuDonnees): number =>
  jeu.x.filter((p, i) => echelon(d.w[0] * p[0] + d.w[1] * p[1] + d.b) === jeu.y[i]).length;

/**
 * Borne de Novikoff (R / γ)² pour les vecteurs augmentés x̃ = (x₁, x₂, 1),
 * avec la marge γ d'une séparatrice connue (a, b, c) : a x₁ + b x₂ + c = 0.
 */
export function borneNovikoff(jeu: JeuDonnees, separatrice: [number, number, number]): { R: number; gamma: number; borne: number } {
  const [a, b, c] = separatrice;
  const norme = Math.hypot(a, b, c);
  let R = 0;
  let gamma = Infinity;
  jeu.x.forEach((p, i) => {
    R = Math.max(R, Math.hypot(p[0], p[1], 1));
    const signe = jeu.y[i] === 1 ? 1 : -1;
    gamma = Math.min(gamma, (signe * (a * p[0] + b * p[1] + c)) / norme);
  });
  return { R, gamma, borne: gamma > 0 ? (R / gamma) ** 2 : Infinity };
}

// ---------------------------------------------------------------- petit MLP (couches denses)

export type Activation = "relu" | "tanh";

export interface Mlp {
  tailles: number[];
  /** W[l][i][j] : poids de l'entrée i vers la sortie j de la couche l. */
  W: number[][][];
  b: number[][];
  activation: Activation;
}

export function creerMlp(tailles: number[], activation: Activation, graine: number): Mlp {
  const alea = hasard(graine);
  const W: number[][][] = [];
  const b: number[][] = [];
  for (let l = 0; l + 1 < tailles.length; l++) {
    const de = tailles[l] ?? 1;
    const ds = tailles[l + 1] ?? 1;
    // He pour ReLU, Xavier pour tanh.
    const ecart = activation === "relu" ? Math.sqrt(2 / de) : Math.sqrt(1 / de);
    W.push(Array.from({ length: de }, () => Array.from({ length: ds }, () => ecart * gaussien(alea))));
    b.push(Array.from({ length: ds }, () => (activation === "relu" ? 0.01 : 0)));
  }
  return { tailles, W, b, activation };
}

const activer = (a: Activation, z: number) => (a === "relu" ? relu(z) : Math.tanh(z));
/** Dérivée de l'activation, exprimée à partir de la sortie h = φ(z). */
const deriveeDepuisSortie = (a: Activation, h: number) => (a === "relu" ? (h > 0 ? 1 : 0) : 1 - h * h);

/** Passe avant pour un point ; renvoie les sorties de chaque couche (la dernière est p). */
export function propager(m: Mlp, x: Point): number[][] {
  const sorties: number[][] = [[x[0], x[1]]];
  for (let l = 0; l < m.W.length; l++) {
    const entree = sorties[l] ?? [];
    const Wl = m.W[l] ?? [];
    const bl = m.b[l] ?? [];
    const derniere = l === m.W.length - 1;
    const sortie = bl.map((bj, j) => {
      let z = bj;
      for (let i = 0; i < entree.length; i++) z += (entree[i] ?? 0) * (Wl[i]?.[j] ?? 0);
      return derniere ? sigmoide(z) : activer(m.activation, z);
    });
    sorties.push(sortie);
  }
  return sorties;
}

export const predire = (m: Mlp, x: Point): number => propager(m, x).at(-1)?.[0] ?? 0.5;

/** Entropie croisée binaire moyenne du réseau sur un jeu de données. */
export function coutMlp(m: Mlp, jeu: JeuDonnees): number {
  let s = 0;
  jeu.x.forEach((p, i) => {
    const q = Math.min(1 - 1e-12, Math.max(1e-12, predire(m, p)));
    s -= jeu.y[i] === 1 ? Math.log(q) : Math.log(1 - q);
  });
  return s / Math.max(1, jeu.x.length);
}

/** Un pas de descente de gradient sur tout le lot (rétropropagation), modifie m en place. */
export function pasMlp(m: Mlp, jeu: JeuDonnees, eta: number): void {
  const n = jeu.x.length;
  if (n === 0) return;
  const gW = m.W.map((Wl) => Wl.map((ligne) => ligne.map(() => 0)));
  const gb = m.b.map((bl) => bl.map(() => 0));
  jeu.x.forEach((p, k) => {
    const sorties = propager(m, p);
    const L = m.W.length;
    // Sortie sigmoïde + entropie croisée : dL/dz = p - y.
    let delta = [((sorties[L]?.[0] ?? 0) - (jeu.y[k] ?? 0)) / n];
    for (let l = L - 1; l >= 0; l--) {
      const entree = sorties[l] ?? [];
      const Wl = m.W[l] ?? [];
      const gWl = gW[l] ?? [];
      const gbl = gb[l] ?? [];
      for (let j = 0; j < delta.length; j++) {
        const dj = delta[j] ?? 0;
        gbl[j] = (gbl[j] ?? 0) + dj;
        for (let i = 0; i < entree.length; i++) {
          const ligne = gWl[i];
          if (ligne) ligne[j] = (ligne[j] ?? 0) + (entree[i] ?? 0) * dj;
        }
      }
      if (l > 0) {
        delta = entree.map((h, i) => {
          let s = 0;
          for (let j = 0; j < delta.length; j++) s += (Wl[i]?.[j] ?? 0) * (delta[j] ?? 0);
          return s * deriveeDepuisSortie(m.activation, h);
        });
      }
    }
  });
  m.W.forEach((Wl, l) =>
    Wl.forEach((ligne, i) => ligne.forEach((_, j) => (ligne[j] = (ligne[j] ?? 0) - eta * (gW[l]?.[i]?.[j] ?? 0)))),
  );
  m.b.forEach((bl, l) => bl.forEach((_, j) => (bl[j] = (bl[j] ?? 0) - eta * (gb[l]?.[j] ?? 0))));
}

export const precision = (m: Mlp, jeu: JeuDonnees): number =>
  jeu.x.filter((p, i) => (predire(m, p) >= 0.5 ? 1 : 0) === jeu.y[i]).length / Math.max(1, jeu.x.length);

// ---------------------------------------------------------------- initialisation et profondeur

/**
 * Écart-type des activations après chaque couche d'un réseau ReLU profond,
 * pour des poids tirés selon N(0, (facteur² / d)).
 * facteur = √2 : He ; facteur = 1 : Xavier ; autre : trop petit ou trop grand.
 */
export function ecartsParCouche(profondeur: number, largeur: number, facteur: number, lot: number, graine: number): number[] {
  const alea = hasard(graine);
  let H: Float64Array[] = Array.from({ length: lot }, () => Float64Array.from({ length: largeur }, () => gaussien(alea)));
  const ecarts: number[] = [];
  for (let l = 0; l < profondeur; l++) {
    const e = facteur / Math.sqrt(largeur);
    const W = Array.from({ length: largeur }, () => Float64Array.from({ length: largeur }, () => e * gaussien(alea)));
    H = H.map((h) => {
      const z = new Float64Array(largeur);
      for (let i = 0; i < largeur; i++) {
        const hi = h[i] ?? 0;
        if (hi === 0) continue;
        const Wi = W[i];
        if (!Wi) continue;
        for (let j = 0; j < largeur; j++) z[j] = (z[j] ?? 0) + hi * (Wi[j] ?? 0);
      }
      for (let j = 0; j < largeur; j++) z[j] = relu(z[j] ?? 0);
      return z;
    });
    let s = 0;
    let s2 = 0;
    let n = 0;
    for (const h of H) for (const v of h) (s += v), (s2 += v * v), n++;
    const moyenne = s / n;
    ecarts.push(Math.sqrt(Math.max(0, s2 / n - moyenne * moyenne)));
  }
  return ecarts;
}

// ---------------------------------------------------------------- softmax et attention

export function softmax(z: number[], temperature = 1): number[] {
  const T = Math.max(temperature, 1e-6);
  const finis = z.filter((v) => Number.isFinite(v));
  const max = finis.length ? Math.max(...finis) : 0;
  const e = z.map((v) => (Number.isFinite(v) ? Math.exp((v - max) / T) : 0));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => (s > 0 ? v / s : 1 / z.length));
}

/** Petit vecteur reproductible associé à un mot (même mot, même vecteur). */
export function plongement(mot: string, dimension: number): number[] {
  let h = 2166136261;
  for (const c of mot.toLowerCase()) h = Math.imul(h ^ (c.codePointAt(0) ?? 0), 16777619);
  const alea = hasard(h >>> 0);
  return Array.from({ length: dimension }, () => gaussien(alea));
}

/** Encodage de position sinusoïdal (Vaswani et al., 2017). */
export function encodagePosition(position: number, dimension: number): number[] {
  return Array.from({ length: dimension }, (_, i) => {
    const angle = position / 10000 ** ((2 * Math.floor(i / 2)) / dimension);
    return i % 2 === 0 ? Math.sin(angle) : Math.cos(angle);
  });
}

function matrice(lignes: number, colonnes: number, alea: () => number, ecart: number): number[][] {
  return Array.from({ length: lignes }, () => Array.from({ length: colonnes }, () => ecart * gaussien(alea)));
}

const produit = (v: number[], M: number[][]): number[] =>
  (M[0] ?? []).map((_, j) => v.reduce((s, vi, i) => s + vi * (M[i]?.[j] ?? 0), 0));

/**
 * Poids d'attention softmax(Q Kᵀ / √d_k) d'une phrase, avec des matrices W_Q, W_K tirées au hasard.
 * Une ligne par mot qui « regarde », une colonne par mot regardé.
 */
export function poidsAttention(mots: string[], options: { causal: boolean; temperature: number; graine: number }): number[][] {
  const d = 16;
  const dk = 8;
  const alea = hasard(options.graine);
  const WQ = matrice(d, dk, alea, 1 / Math.sqrt(d));
  const WK = matrice(d, dk, alea, 1 / Math.sqrt(d));
  const X = mots.map((m, i) => plongement(m, d).map((v, k) => v + (encodagePosition(i, d)[k] ?? 0)));
  const Q = X.map((x) => produit(x, WQ));
  const K = X.map((x) => produit(x, WK));
  return Q.map((q, i) =>
    softmax(
      K.map((k, j) => (options.causal && j > i ? -Infinity : q.reduce((s, qi, t) => s + qi * (k[t] ?? 0), 0) / Math.sqrt(dk))),
      options.temperature,
    ),
  );
}

// ---------------------------------------------------------------- élagage

/**
 * Masque d'élagage : true pour les poids gardés. On retire la fraction `taux` des poids,
 * soit ceux de plus petite valeur absolue, soit au hasard.
 */
export function masqueElagage(poids: number[], taux: number, mode: "magnitude" | "hasard", graine: number): boolean[] {
  const n = poids.length;
  const aRetirer = Math.round(Math.min(1, Math.max(0, taux)) * n);
  const ordre = poids.map((_, i) => i);
  if (mode === "magnitude") {
    ordre.sort((i, j) => Math.abs(poids[i] ?? 0) - Math.abs(poids[j] ?? 0));
  } else {
    const alea = hasard(graine);
    for (let i = n - 1; i > 0; i--) {
      const j = Math.floor(alea() * (i + 1));
      [ordre[i], ordre[j]] = [ordre[j] ?? 0, ordre[i] ?? 0];
    }
  }
  const garde = poids.map(() => true);
  for (let k = 0; k < aRetirer; k++) garde[ordre[k] ?? 0] = false;
  return garde;
}

/** Part de la norme de Frobenius (au carré) conservée par le masque. */
export function normeConservee(poids: number[], garde: boolean[]): number {
  const total = poids.reduce((s, v) => s + v * v, 0);
  const reste = poids.reduce((s, v, i) => s + (garde[i] ? v * v : 0), 0);
  return total > 0 ? reste / total : 1;
}

// ---------------------------------------------------------------- surfaces de coût (descente 3D)

export type NomSurface = "logistique" | "vallee" | "deux_creux";

export interface Surface {
  f: (w: Point) => number;
  gradient: (w: Point) => Point;
  bornes: [number, number];
}

/** Entropie croisée d'une régression logistique sans biais sur deux nuages gaussiens fixes. */
function surfaceLogistique(): Surface {
  const alea = hasard(7);
  const xs: Point[] = [];
  const ys: number[] = [];
  for (let i = 0; i < 80; i++) {
    const c = i % 2;
    const centre: Point = c === 1 ? [1.0, 0.4] : [-1.0, -0.4];
    xs.push([centre[0] + 0.9 * gaussien(alea), centre[1] + 0.5 * gaussien(alea)]);
    ys.push(c);
  }
  const f = (w: Point) => {
    let s = 0;
    xs.forEach((x, i) => {
      const z = w[0] * x[0] + w[1] * x[1];
      // ln(1 + e^{-z}) pour y = 1, ln(1 + e^{z}) pour y = 0, écrits sans débordement.
      const t = ys[i] === 1 ? -z : z;
      s += t > 0 ? t + Math.log1p(Math.exp(-t)) : Math.log1p(Math.exp(t));
    });
    return s / xs.length;
  };
  const gradient = (w: Point): Point => {
    let g0 = 0;
    let g1 = 0;
    xs.forEach((x, i) => {
      const e = sigmoide(w[0] * x[0] + w[1] * x[1]) - (ys[i] ?? 0);
      g0 += e * x[0];
      g1 += e * x[1];
    });
    return [g0 / xs.length, g1 / xs.length];
  };
  return { f, gradient, bornes: [-4, 4] };
}

export function surfaceDeCout(nom: NomSurface): Surface {
  if (nom === "logistique") return surfaceLogistique();
  if (nom === "vallee") {
    return {
      f: ([a, b]) => 0.5 * (a * a + 12 * b * b) / 4,
      gradient: ([a, b]) => [a / 4, (12 * b) / 4],
      bornes: [-3, 3],
    };
  }
  // Deux creux de profondeurs différentes : la descente trouve celui du côté où elle part.
  const f = ([a, b]: Point) =>
    0.08 * (a * a + b * b) - 1.2 * Math.exp(-((a - 1.3) ** 2 + (b - 0.6) ** 2)) - 0.8 * Math.exp(-((a + 1.2) ** 2 + (b + 0.9) ** 2) / 0.8);
  const gradient = ([a, b]: Point): Point => {
    const e1 = Math.exp(-((a - 1.3) ** 2 + (b - 0.6) ** 2));
    const e2 = Math.exp(-((a + 1.2) ** 2 + (b + 0.9) ** 2) / 0.8);
    return [
      0.16 * a + 2.4 * (a - 1.3) * e1 + 2 * (a + 1.2) * e2,
      0.16 * b + 2.4 * (b - 0.6) * e1 + 2 * (b + 0.9) * e2,
    ];
  };
  return { f, gradient, bornes: [-3, 3] };
}

/** Trajectoire de la descente de gradient depuis w0. S'arrête si les valeurs explosent. */
export function trajectoire(s: Surface, w0: Point, eta: number, pas: number): Point[] {
  const chemin: Point[] = [w0];
  let w = w0;
  for (let k = 0; k < pas; k++) {
    const g = s.gradient(w);
    w = [w[0] - eta * g[0], w[1] - eta * g[1]];
    if (!Number.isFinite(w[0]) || !Number.isFinite(w[1]) || Math.abs(w[0]) > 1e3 || Math.abs(w[1]) > 1e3) break;
    chemin.push(w);
  }
  return chemin;
}

// ---------------------------------------------------------------- différences finies

export const fonctionTest = (w: number): number => Math.sin(2 * w) + 0.3 * w * w;
export const deriveeTest = (w: number): number => 2 * Math.cos(2 * w) + 0.6 * w;

export const differenceCentree = (f: (w: number) => number, w: number, eps: number): number => (f(w + eps) - f(w - eps)) / (2 * eps);
export const differenceAvant = (f: (w: number) => number, w: number, eps: number): number => (f(w + eps) - f(w)) / eps;
