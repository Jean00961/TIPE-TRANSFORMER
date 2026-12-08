import { useCallback, useEffect, useRef, useState, type KeyboardEvent, type PointerEvent, type RefObject } from "react";
import type { Camera } from "./espace3d";
import { bornerTangage } from "./espace3d";

export type Dessin = (ctx: CanvasRenderingContext2D, largeur: number, hauteur: number) => void;

/**
 * Toile nette sur écran haute densité, redimensionnée avec son conteneur.
 * La fonction de dessin est rappelée après chaque rendu React et à chaque changement de taille ;
 * `redessiner` permet de la rappeler depuis une animation sans passer par React.
 */
export function useToile(dessiner: Dessin) {
  const ref = useRef<HTMLCanvasElement>(null);
  const dessinRef = useRef(dessiner);
  dessinRef.current = dessiner;
  const taille = useRef({ largeur: 0, hauteur: 0 });

  const redessiner = useCallback(() => {
    const toile = ref.current;
    const ctx = toile?.getContext("2d");
    const { largeur, hauteur } = taille.current;
    if (!toile || !ctx || largeur === 0 || hauteur === 0) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, largeur, hauteur);
    dessinRef.current(ctx, largeur, hauteur);
  }, []);

  useEffect(() => {
    const toile = ref.current;
    if (!toile) return;
    const ajuster = () => {
      const r = toile.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const l = Math.round(r.width * dpr);
      const h = Math.round(r.height * dpr);
      if (toile.width !== l || toile.height !== h) {
        toile.width = l;
        toile.height = h;
      }
      taille.current = { largeur: r.width, hauteur: r.height };
      redessiner();
    };
    ajuster();
    const observateur = new ResizeObserver(ajuster);
    observateur.observe(toile);
    return () => observateur.disconnect();
  }, [redessiner]);

  useEffect(() => {
    redessiner();
  });

  return { ref, redessiner, taille };
}

/** Vrai tant que l'élément est (au moins en partie) à l'écran. */
export function useVisible(ref: RefObject<Element>, marge = "120px"): boolean {
  const [visible, setVisible] = useState(false);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    if (typeof IntersectionObserver === "undefined") {
      setVisible(true);
      return;
    }
    const observateur = new IntersectionObserver(([entree]) => setVisible(!!entree?.isIntersecting), { rootMargin: marge });
    observateur.observe(el);
    return () => observateur.disconnect();
  }, [ref, marge]);
  return visible;
}

export const mouvementReduit = (): boolean =>
  typeof window !== "undefined" && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

/**
 * Boucle d'animation : `pas(dt)` est appelé à chaque image tant que `actif` est vrai.
 * Elle s'arrête d'elle-même quand l'onglet est caché (requestAnimationFrame est suspendu).
 */
export function useBoucle(actif: boolean, pas: (dt: number) => void) {
  const pasRef = useRef(pas);
  pasRef.current = pas;
  useEffect(() => {
    if (!actif) return;
    let id = 0;
    let avant = performance.now();
    const image = (t: number) => {
      const dt = Math.min(0.05, (t - avant) / 1000);
      avant = t;
      pasRef.current(dt);
      id = requestAnimationFrame(image);
    };
    id = requestAnimationFrame(image);
    return () => cancelAnimationFrame(id);
  }, [actif]);
}

/** Position du pointeur dans le repère CSS de la toile. */
export function positionPointeur(e: { clientX: number; clientY: number }, toile: HTMLCanvasElement): { x: number; y: number } {
  const r = toile.getBoundingClientRect();
  return { x: e.clientX - r.left, y: e.clientY - r.top };
}

/**
 * Caméra en orbite : on fait tourner la scène en la tirant (souris, doigt ou flèches du clavier).
 * Tant que personne n'y a touché, elle tourne doucement toute seule.
 */
export function useOrbite(initiale: Camera) {
  const camera = useRef<Camera>({ ...initiale });
  const [touchee, setTouchee] = useState(false);
  const glisse = useRef<{ x: number; y: number } | null>(null);

  const gestionnaires = {
    onPointerDown: (e: PointerEvent<HTMLCanvasElement>) => {
      glisse.current = { x: e.clientX, y: e.clientY };
      e.currentTarget.setPointerCapture(e.pointerId);
      setTouchee(true);
    },
    onPointerMove: (e: PointerEvent<HTMLCanvasElement>) => {
      if (!glisse.current) return;
      const dx = e.clientX - glisse.current.x;
      const dy = e.clientY - glisse.current.y;
      glisse.current = { x: e.clientX, y: e.clientY };
      camera.current.lacet -= dx * 0.01;
      camera.current.tangage = bornerTangage(camera.current.tangage + dy * 0.01);
    },
    onPointerUp: () => {
      glisse.current = null;
    },
    onPointerCancel: () => {
      glisse.current = null;
    },
    onKeyDown: (e: KeyboardEvent<HTMLCanvasElement>) => {
      const c = camera.current;
      const pasAngle = 0.12;
      if (e.key === "ArrowLeft") c.lacet += pasAngle;
      else if (e.key === "ArrowRight") c.lacet -= pasAngle;
      else if (e.key === "ArrowUp") c.tangage = bornerTangage(c.tangage + pasAngle);
      else if (e.key === "ArrowDown") c.tangage = bornerTangage(c.tangage - pasAngle);
      else if (e.key === "+" || e.key === "=") c.zoom = Math.min(1.8, c.zoom * 1.1);
      else if (e.key === "-") c.zoom = Math.max(0.6, c.zoom / 1.1);
      else return;
      e.preventDefault();
      setTouchee(true);
    },
  };

  const zoomer = (facteur: number) => {
    camera.current.zoom = Math.min(1.8, Math.max(0.6, camera.current.zoom * facteur));
    setTouchee(true);
  };

  const recentrer = () => {
    camera.current = { ...initiale };
    setTouchee(false);
  };

  return { camera, touchee, gestionnaires, zoomer, recentrer };
}
