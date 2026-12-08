import { AnimatePresence, motion, useScroll, useSpring } from "motion/react";
import { useEffect, useRef, useState } from "react";
import { usePalette } from "../visuels/couleurs";
import { mouvementReduit } from "../visuels/toile";
import { Icone } from "./Icone";

/** Fine barre en haut de l'écran : la part de la page déjà lue. */
export function ProgressionLecture() {
  const { scrollYProgress } = useScroll();
  const echelle = useSpring(scrollYProgress, { stiffness: 220, damping: 32, mass: 0.3 });
  return <motion.div className="progression-lecture" style={{ scaleX: echelle }} aria-hidden="true" />;
}

/** Bouton « revenir en haut », qui apparaît une fois qu'on a bien défilé. */
export function RetourEnHaut() {
  const [visible, setVisible] = useState(false);
  useEffect(() => {
    const surDefilement = () => setVisible(window.scrollY > 700);
    surDefilement();
    window.addEventListener("scroll", surDefilement, { passive: true });
    return () => window.removeEventListener("scroll", surDefilement);
  }, []);
  return (
    <AnimatePresence>
      {visible && (
        <motion.button
          type="button"
          className="retour-haut"
          onClick={() => window.scrollTo({ top: 0, behavior: mouvementReduit() ? "auto" : "smooth" })}
          aria-label="Revenir en haut de la page"
          title="Revenir en haut"
          initial={{ opacity: 0, y: 16, scale: 0.8 }}
          animate={{ opacity: 1, y: 0, scale: 1 }}
          exit={{ opacity: 0, y: 16, scale: 0.8 }}
          whileHover={{ y: -3 }}
          whileTap={{ scale: 0.92 }}
        >
          <Icone nom="haut" />
        </motion.button>
      )}
    </AnimatePresence>
  );
}

/**
 * Halo lumineux qui suit la souris sur les cartes : on pose sa position (--mx, --my)
 * sur la carte survolée, le CSS dessine le dégradé.
 */
export function useHaloSouris() {
  useEffect(() => {
    if (window.matchMedia("(hover: none)").matches) return;
    let derniere: HTMLElement | null = null;
    const bouge = (e: PointerEvent) => {
      const cible = (e.target as Element | null)?.closest?.<HTMLElement>(".carte, .visuel, .parcours, .pagination__lien, .galerie__figure");
      if (derniere && derniere !== cible) {
        derniere.style.removeProperty("--mx");
        derniere.style.removeProperty("--my");
      }
      derniere = cible ?? null;
      if (!cible) return;
      const r = cible.getBoundingClientRect();
      cible.style.setProperty("--mx", `${e.clientX - r.left}px`);
      cible.style.setProperty("--my", `${e.clientY - r.top}px`);
    };
    window.addEventListener("pointermove", bouge, { passive: true });
    return () => window.removeEventListener("pointermove", bouge);
  }, []);
}

interface Particule {
  x: number;
  y: number;
  vx: number;
  vy: number;
  angle: number;
  va: number;
  couleur: string;
  taille: number;
}

/** Pluie de confettis, lancée chaque fois que `declencheur` augmente. */
export function Confettis({ declencheur }: { declencheur: number }) {
  const toile = useRef<HTMLCanvasElement>(null);
  const p = usePalette();
  const couleurs = [p.accent, p.accent2, p.classe1, p.ok, p.alerte];
  const couleursRef = useRef(couleurs);
  couleursRef.current = couleurs;

  useEffect(() => {
    if (declencheur === 0 || mouvementReduit()) return;
    const canvas = toile.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const l = window.innerWidth;
    const h = window.innerHeight;
    canvas.width = l * dpr;
    canvas.height = h * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const particules: Particule[] = Array.from({ length: 160 }, (_, k) => {
      // Deux canons, en bas à gauche et en bas à droite, qui tirent vers le centre et vers le haut.
      const gauche = k % 2 === 0;
      return {
        x: gauche ? l * 0.08 : l * 0.92,
        y: h + 10,
        vx: (gauche ? 1 : -1) * (2 + Math.random() * 9),
        vy: -(12 + Math.random() * 10) * Math.min(1.3, h / 800),
        angle: Math.random() * Math.PI,
        va: (Math.random() - 0.5) * 0.4,
        couleur: couleursRef.current[k % couleursRef.current.length] ?? "#888",
        taille: 6 + Math.random() * 6,
      };
    });
    let id = 0;
    const debut = performance.now();
    const image = (t: number) => {
      const age = (t - debut) / 1000;
      ctx.clearRect(0, 0, l, h);
      for (const q of particules) {
        q.vy += 0.32;
        q.vx *= 0.99;
        q.x += q.vx;
        q.y += q.vy;
        q.angle += q.va;
        ctx.save();
        ctx.translate(q.x, q.y);
        ctx.rotate(q.angle);
        ctx.globalAlpha = Math.max(0, 1 - age / 3);
        ctx.fillStyle = q.couleur;
        ctx.fillRect(-q.taille / 2, -q.taille / 4, q.taille, q.taille / 2);
        ctx.restore();
      }
      if (age < 3) id = requestAnimationFrame(image);
      else ctx.clearRect(0, 0, l, h);
    };
    id = requestAnimationFrame(image);
    return () => {
      cancelAnimationFrame(id);
      ctx.clearRect(0, 0, l, h);
    };
  }, [declencheur]);

  return <canvas ref={toile} className="confettis" aria-hidden="true" />;
}
