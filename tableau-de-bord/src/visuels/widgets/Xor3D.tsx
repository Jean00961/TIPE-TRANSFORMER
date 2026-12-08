import { useMemo, useState } from "react";
import { Bascule, Commandes, Mesure, Mesures, Note } from "../commandes";
import { couleurNiveau, usePalette } from "../couleurs";
import { dessinerElements, dessinerSol, elementBille, elementsPlan, elementsSurface, type Element3D } from "../dessin3d";
import { relu } from "../modeles";
import { Scene3D } from "../Scene3D";

// Domaine affiché : x₁, x₂ dans [-0,25 ; 1,25], ramené sur [-1, 1] pour la scène.
const MIN = -0.25;
const MAX = 1.25;
const versScene = (v: number) => -1 + (2 * (v - MIN)) / (MAX - MIN);
// s varie de -0,5 à 1 sur ce domaine ; ramené sur [-0,6 ; 0,6].
const hauteur = (s: number) => ((s - 0.25) / 0.75) * 0.6;
const SOL = -0.75;

const sortie = (x1: number, x2: number) => relu(x1 + x2) - 2 * relu(x1 + x2 - 1);

const POINTS: { x: [number, number]; y: number }[] = [
  { x: [0, 0], y: 0 },
  { x: [0, 1], y: 1 },
  { x: [1, 0], y: 1 },
  { x: [1, 1], y: 0 },
];

/** La sortie du réseau 2-2-1 de XOR en relief : le plan s = 0,5 sépare les deux classes. */
export default function Xor3D() {
  const p = usePalette();
  const [plan, setPlan] = useState(true);
  const [surface, setSurface] = useState(true);
  const N = 33;

  const hauteurs = useMemo(
    () =>
      Array.from({ length: N }, (_, i) =>
        Array.from({ length: N }, (_, j) => {
          const x1 = MIN + ((MAX - MIN) * j) / (N - 1);
          const x2 = MIN + ((MAX - MIN) * i) / (N - 1);
          return hauteur(sortie(x1, x2));
        }),
      ),
    [],
  );

  return (
    <div className="visuel-corps">
      <Commandes>
        <Bascule libelle="Surface $s(x_1, x_2)$" coche={surface} onChange={setSurface} />
        <Bascule libelle="Plan $s = 0{,}5$" coche={plan} onChange={setPlan} />
      </Commandes>
      <Scene3D
        libelle="Surface de la sortie s du réseau de XOR au-dessus du plan (x₁, x₂), avec les quatre points"
        dessiner={(ctx, l, h, cam) => {
          dessinerSol(ctx, cam, l, h, p, SOL, { x: "x₁", y: "x₂", z: "s" });
          const elements: Element3D[] = [];
          if (surface) elements.push(...elementsSurface(hauteurs, cam, l, h, (t) => couleurNiveau(p, t), { opacite: plan ? 0.92 : 1 }));
          if (plan) elements.push(...elementsPlan(hauteur(0.5), cam, l, h, p.texte, p.sombre ? 0.16 : 0.12, 12));
          for (const pt of POINTS) {
            const s = sortie(pt.x[0], pt.x[1]);
            elements.push(
              ...elementBille([versScene(pt.x[0]), versScene(pt.x[1]), hauteur(s) + 0.05], cam, l, h, 9, pt.y === 1 ? p.classe1 : p.classe0, {
                contour: p.surface,
                tigeJusqua: SOL,
                tige: p.texteDoux,
              }),
            );
          }
          dessinerElements(ctx, elements);
        }}
      />
      <Mesures>
        <Mesure libelle="$(0,0)$ et $(1,1)$" valeur="s = 0 : sous le plan" />
        <Mesure libelle="$(0,1)$ et $(1,0)$" valeur="s = 1 : au-dessus" ton="ok" />
      </Mesures>
      <Note texte="Dans le plan $(x_1, x_2)$, aucune droite ne sépare XOR. La couche cachée plie le plan (deux ReLU) : vu en relief, un simple seuil horizontal $s = 0{,}5$ suffit. Tirez la scène pour la faire tourner." />
    </div>
  );
}
