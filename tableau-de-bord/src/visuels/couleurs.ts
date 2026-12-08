import { useEffect, useState } from "react";

/** Couleurs du thème lues dans les variables CSS, pour dessiner dans les toiles. */
export interface Palette {
  fond: string;
  surface: string;
  surface2: string;
  texte: string;
  texteDoux: string;
  bordure: string;
  accent: string;
  accent2: string;
  ok: string;
  alerte: string;
  danger: string;
  /** Classe 0 (bleu) et classe 1 (orange), comme dans les figures matplotlib du dépôt. */
  classe0: string;
  classe1: string;
  /** Palette divergente du plan des probabilités : p = 0, p = 0,5, p = 1. */
  champ0: string;
  champNeutre: string;
  champ1: string;
  sombre: boolean;
}

const DEFAUT: Palette = {
  fond: "#f5f4f0",
  surface: "#ffffff",
  surface2: "#efede7",
  texte: "#17171c",
  texteDoux: "#5f5e66",
  bordure: "#e3e1da",
  accent: "#4f46e5",
  accent2: "#0891b2",
  ok: "#15803d",
  alerte: "#b45309",
  danger: "#c0262d",
  classe0: "#2856a3",
  classe1: "#d9692c",
  champ0: "#8fb3e6",
  champNeutre: "#fbfaf7",
  champ1: "#f4ae7e",
  sombre: false,
};

function lirePalette(): Palette {
  if (typeof document === "undefined") return DEFAUT;
  const style = getComputedStyle(document.documentElement);
  const v = (nom: string, defaut: string) => style.getPropertyValue(nom).trim() || defaut;
  return {
    fond: v("--fond", DEFAUT.fond),
    surface: v("--surface", DEFAUT.surface),
    surface2: v("--surface-2", DEFAUT.surface2),
    texte: v("--texte", DEFAUT.texte),
    texteDoux: v("--texte-doux", DEFAUT.texteDoux),
    bordure: v("--bordure", DEFAUT.bordure),
    accent: v("--accent", DEFAUT.accent),
    accent2: v("--accent-2", DEFAUT.accent2),
    ok: v("--ok", DEFAUT.ok),
    alerte: v("--alerte", DEFAUT.alerte),
    danger: v("--danger", DEFAUT.danger),
    classe0: v("--classe-0", DEFAUT.classe0),
    classe1: v("--classe-1", DEFAUT.classe1),
    champ0: v("--champ-0", DEFAUT.champ0),
    champNeutre: v("--champ-neutre", DEFAUT.champNeutre),
    champ1: v("--champ-1", DEFAUT.champ1),
    sombre: v("color-scheme", "light") === "dark",
  };
}

/** Palette courante, relue quand le thème change (bouton du site ou réglage du système). */
export function usePalette(): Palette {
  const [palette, setPalette] = useState<Palette>(lirePalette);
  useEffect(() => {
    const relire = () => setPalette(lirePalette());
    const observateur = new MutationObserver(relire);
    observateur.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    const media = window.matchMedia("(prefers-color-scheme: dark)");
    media.addEventListener("change", relire);
    return () => {
      observateur.disconnect();
      media.removeEventListener("change", relire);
    };
  }, []);
  return palette;
}

/** "#rrggbb" ou "#rgb" vers [r, g, b]. Une couleur illisible donne du gris. */
export function rgb(hex: string): [number, number, number] {
  let h = hex.trim().replace("#", "");
  if (h.length === 3) h = h.replace(/./g, (c) => c + c);
  const n = Number.parseInt(h.slice(0, 6), 16);
  if (h.length < 6 || Number.isNaN(n)) return [128, 128, 128];
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

export function alpha(hex: string, a: number): string {
  const [r, g, b] = rgb(hex);
  return `rgba(${r}, ${g}, ${b}, ${a})`;
}

/** Mélange linéaire de deux couleurs, t dans [0, 1]. */
export function melanger(a: string, b: string, t: number): [number, number, number] {
  const ca = rgb(a);
  const cb = rgb(b);
  const u = Math.min(1, Math.max(0, t));
  return [ca[0] + (cb[0] - ca[0]) * u, ca[1] + (cb[1] - ca[1]) * u, ca[2] + (cb[2] - ca[2]) * u];
}

/**
 * Couleur d'une probabilité p(classe 1) : palette divergente propre au thème
 * (bleu → neutre → orange). `intensite` = 1 atteint les couleurs pleines en p = 0 et p = 1.
 */
export function couleurProba(p: Palette, q: number, intensite = 1): [number, number, number] {
  const t = Math.min(1, Math.max(0, Math.abs(q - 0.5) * 2 * intensite));
  return melanger(p.champNeutre, q < 0.5 ? p.champ0 : p.champ1, t);
}

/** Comme couleurProba, mais par tranches de 0,1 (courbes de niveau, comme contourf de matplotlib). */
export function couleurProbaNiveaux(p: Palette, q: number): [number, number, number] {
  const tranche = Math.min(9, Math.max(0, Math.floor(q * 10)));
  return couleurProba(p, (tranche + 0.5) / 10, 1);
}

/** Dégradé pour les surfaces 3D : creux en accent froid, sommets en chaud. */
export function couleurNiveau(p: Palette, t: number): [number, number, number] {
  const u = Math.min(1, Math.max(0, t));
  return u < 0.5 ? melanger(p.accent2, p.accent, u * 2) : melanger(p.accent, p.classe1, (u - 0.5) * 2);
}

export const css = ([r, g, b]: [number, number, number], a = 1): string =>
  `rgba(${Math.round(r)}, ${Math.round(g)}, ${Math.round(b)}, ${a})`;
