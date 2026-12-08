import { useEffect, useRef } from "react";
import { alpha, usePalette } from "../visuels/couleurs";
import { hasard } from "../visuels/modeles";
import { mouvementReduit, positionPointeur, useBoucle, useToile, useVisible } from "../visuels/toile";

interface Impulsion {
  couche: number;
  de: number;
  vers: number;
  t: number;
  vitesse: number;
}

const COUCHES = [4, 7, 7, 6, 3];

/** Décor de l'en-tête : un réseau de neurones où circulent des signaux. Il suit la souris. */
export function ReseauAnime() {
  const p = usePalette();
  const conteneur = useRef<HTMLDivElement>(null);
  const visible = useVisible(conteneur, "0px");
  const impulsions = useRef<Impulsion[]>([]);
  const souris = useRef<{ x: number; y: number } | null>(null);
  const alea = useRef(hasard(42));
  const temps = useRef(0);
  const reduit = useRef(mouvementReduit());

  const position = (c: number, i: number, l: number, h: number) => {
    const n = COUCHES[c] ?? 1;
    // Le réseau occupe la moitié droite sur grand écran, tout le fond sur petit.
    const gauche = l > 720 ? l * 0.62 : l * 0.08;
    const x = gauche + ((l * 0.95 - gauche) * c) / (COUCHES.length - 1);
    const pas = (h * 0.78) / Math.max(1, n - 1);
    const ondulation = Math.sin(temps.current * 0.6 + c * 1.3 + i) * 3;
    return { x, y: h / 2 + (i - (n - 1) / 2) * Math.min(pas, 44) + ondulation };
  };

  const { ref, redessiner } = useToile((ctx, l, h) => {
    const m = souris.current;
    const proche = (x: number, y: number) => (m ? Math.max(0, 1 - Math.hypot(x - m.x, y - m.y) / 160) : 0);
    for (let c = 0; c + 1 < COUCHES.length; c++) {
      for (let i = 0; i < (COUCHES[c] ?? 0); i++) {
        const a = position(c, i, l, h);
        for (let j = 0; j < (COUCHES[c + 1] ?? 0); j++) {
          const b = position(c + 1, j, l, h);
          const halo = Math.max(proche(a.x, a.y), proche(b.x, b.y));
          ctx.strokeStyle = alpha(p.accent, 0.07 + 0.25 * halo);
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(a.x, a.y);
          ctx.lineTo(b.x, b.y);
          ctx.stroke();
        }
      }
    }
    for (const imp of impulsions.current) {
      const a = position(imp.couche, imp.de, l, h);
      const b = position(imp.couche + 1, imp.vers, l, h);
      const x = a.x + (b.x - a.x) * imp.t;
      const y = a.y + (b.y - a.y) * imp.t;
      const g = ctx.createRadialGradient(x, y, 0, x, y, 9);
      g.addColorStop(0, alpha(p.accent2, 0.95));
      g.addColorStop(1, alpha(p.accent2, 0));
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.arc(x, y, 9, 0, 2 * Math.PI);
      ctx.fill();
    }
    COUCHES.forEach((n, c) => {
      for (let i = 0; i < n; i++) {
        const { x, y } = position(c, i, l, h);
        const halo = proche(x, y);
        ctx.beginPath();
        ctx.arc(x, y, 5 + 3 * halo, 0, 2 * Math.PI);
        ctx.fillStyle = p.surface;
        ctx.fill();
        ctx.lineWidth = 2;
        ctx.strokeStyle = alpha(c === COUCHES.length - 1 ? p.classe1 : p.accent, 0.55 + 0.45 * halo);
        ctx.stroke();
      }
    });
  });

  // La souris est suivie sur tout l'en-tête (le texte passe par-dessus la toile).
  useEffect(() => {
    const parent = conteneur.current?.parentElement;
    const toile = ref.current;
    if (!parent || !toile) return;
    const bouge = (e: globalThis.PointerEvent) => (souris.current = positionPointeur(e, toile));
    const sort = () => (souris.current = null);
    parent.addEventListener("pointermove", bouge);
    parent.addEventListener("pointerleave", sort);
    return () => {
      parent.removeEventListener("pointermove", bouge);
      parent.removeEventListener("pointerleave", sort);
    };
  }, [ref]);

  useBoucle(visible && !reduit.current, (dt) => {
    temps.current += dt;
    const liste = impulsions.current;
    if (liste.length < 26 && alea.current() < dt * 9) {
      const couche = Math.floor(alea.current() * (COUCHES.length - 1));
      liste.push({
        couche,
        de: Math.floor(alea.current() * (COUCHES[couche] ?? 1)),
        vers: Math.floor(alea.current() * (COUCHES[couche + 1] ?? 1)),
        t: 0,
        vitesse: 0.5 + alea.current() * 0.7,
      });
    }
    for (const imp of liste) imp.t += dt * imp.vitesse;
    // Une impulsion arrivée repart parfois vers la couche suivante : le signal se propage.
    impulsions.current = liste.flatMap((imp) => {
      if (imp.t < 1) return [imp];
      if (imp.couche + 2 < COUCHES.length && alea.current() < 0.7) {
        return [{ ...imp, couche: imp.couche + 1, de: imp.vers, vers: Math.floor(alea.current() * (COUCHES[imp.couche + 2] ?? 1)), t: 0 }];
      }
      return [];
    });
    redessiner();
  });

  return (
    <div className="reseau-anime" ref={conteneur} aria-hidden="true">
      <canvas ref={ref} />
    </div>
  );
}
