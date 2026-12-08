import { useRef } from "react";
import type { Camera } from "./espace3d";
import { mouvementReduit, useBoucle, useOrbite, useToile, useVisible } from "./toile";

export type Dessin3D = (ctx: CanvasRenderingContext2D, largeur: number, hauteur: number, camera: Camera) => void;

/**
 * Toile 3D qu'on fait tourner en la tirant. Redessinée à chaque image tant qu'elle est à l'écran ;
 * tourne lentement toute seule tant qu'on n'y a pas touché (sauf si l'on a demandé moins d'animations).
 */
export function Scene3D({ dessiner, libelle, initiale }: { dessiner: Dessin3D; libelle: string; initiale?: Camera }) {
  const { camera, touchee, gestionnaires, zoomer, recentrer } = useOrbite(initiale ?? { lacet: -0.7, tangage: 0.55, zoom: 1 });
  const { ref, redessiner } = useToile((ctx, l, h) => dessiner(ctx, l, h, camera.current));
  const conteneur = useRef<HTMLDivElement>(null);
  const visible = useVisible(conteneur);
  const reduit = useRef(mouvementReduit());

  useBoucle(visible, (dt) => {
    if (!touchee && !reduit.current) camera.current.lacet += dt * 0.25;
    redessiner();
  });

  return (
    <div className="scene3d" ref={conteneur}>
      <canvas
        ref={ref}
        className="toile toile--3d"
        role="img"
        aria-label={`${libelle}. Faire tourner : tirer avec la souris ou le doigt, ou flèches du clavier ; + et − pour zoomer.`}
        tabIndex={0}
        {...gestionnaires}
      />
      <div className="scene3d__outils">
        <button type="button" className="bouton-icone bouton-icone--petit" onClick={() => zoomer(1.15)} aria-label="Zoomer">
          +
        </button>
        <button type="button" className="bouton-icone bouton-icone--petit" onClick={() => zoomer(1 / 1.15)} aria-label="Dézoomer">
          −
        </button>
        <button type="button" className="bouton-icone bouton-icone--petit" onClick={recentrer} aria-label="Revenir à la vue de départ" title="Vue de départ">
          ⟲
        </button>
      </div>
      <span className="scene3d__aide" aria-hidden="true">
        {touchee ? "Tirer pour tourner" : "Tirez pour faire tourner"}
      </span>
    </div>
  );
}
