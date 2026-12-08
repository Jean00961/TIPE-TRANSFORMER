import { useEffect, useMemo, useRef, useState } from "react";
import { Choix, Commandes, Curseur, Mesure, Mesures, Note, nombre } from "../commandes";
import { couleurNiveau, usePalette } from "../couleurs";
import { dessinerElements, dessinerSol, elementBille, elementsChemin, elementsSurface, type Element3D } from "../dessin3d";
import { hasard, surfaceDeCout, trajectoire, type NomSurface, type Point } from "../modeles";
import { Scene3D } from "../Scene3D";
import { useBoucle } from "../toile";

const N = 36;
const PAS = 60;
const SOL = -0.85;

const REGLAGES: Record<NomSurface, { eta: [number, number, number]; depart: Point; note: string }> = {
  logistique: {
    eta: [0.1, 12, 2],
    depart: [-3.2, 3.2],
    note: "Le coût de la régression logistique de S2 (deux nuages, sans biais) est convexe : un seul creux, que la descente atteint quel que soit le départ. Avec un très grand $\\eta$, elle zigzague.",
  },
  vallee: {
    eta: [0.02, 0.8, 0.3],
    depart: [-2.6, 1.8],
    note: "Vallée étroite : la courbure est 12 fois plus forte selon $w_2$. Au-delà de $\\eta = 2/3$, la descente rebondit d'un flanc à l'autre et diverge ; trop petit, elle avance à peine le long du fond.",
  },
  deux_creux: {
    eta: [0.02, 1.5, 0.3],
    depart: [-0.2, 2.6],
    note: "Deux creux : la descente tombe dans celui du côté où elle part, pas forcément le plus profond. Changez le départ pour voir.",
  },
};

/** Surface de coût L(w₁, w₂) en relief, et la trajectoire de la descente de gradient. */
export default function Descente3D() {
  const p = usePalette();
  const [nom, setNom] = useState<NomSurface>("logistique");
  const [eta, setEta] = useState(REGLAGES.logistique.eta[2]);
  const [depart, setDepart] = useState<Point>(REGLAGES.logistique.depart);
  const [montres, setMontres] = useState(0);
  const graine = useRef(11);
  const accumulateur = useRef(0);

  const surface = useMemo(() => surfaceDeCout(nom), [nom]);
  const [bmin, bmax] = surface.bornes;

  // Valeurs du coût sur la grille, ramenées dans [-0,7 ; 0,7] pour la scène.
  const { hauteurs, fmin, fmax } = useMemo(() => {
    const g = Array.from({ length: N }, (_, i) =>
      Array.from({ length: N }, (_, j) => surface.f([bmin + ((bmax - bmin) * j) / (N - 1), bmin + ((bmax - bmin) * i) / (N - 1)])),
    );
    const valeurs = g.flat();
    const mini = Math.min(...valeurs);
    const maxi = Math.max(...valeurs);
    const etendue = maxi - mini || 1;
    return { hauteurs: g.map((ligne) => ligne.map((v) => -0.7 + (1.4 * (v - mini)) / etendue)), fmin: mini, fmax: maxi };
  }, [surface, bmin, bmax]);

  const z = (v: number) => -0.7 + (1.4 * (v - fmin)) / (fmax - fmin || 1);
  const versScene = (v: number) => -1 + (2 * (v - bmin)) / (bmax - bmin);

  const chemin = useMemo(() => trajectoire(surface, depart, eta, PAS), [surface, depart, eta]);
  const diverge = chemin.length < PAS + 1;
  const visibles = chemin.slice(0, Math.max(1, Math.min(montres, chemin.length)));
  const dernier = visibles.at(-1) ?? depart;

  // À chaque changement de réglage, la trajectoire se redessine pas à pas.
  useEffect(() => {
    setMontres(1);
    accumulateur.current = 0;
  }, [chemin]);
  useBoucle(montres < chemin.length, (dt) => {
    accumulateur.current += dt * 30;
    if (accumulateur.current >= 1) {
      const n = Math.floor(accumulateur.current);
      accumulateur.current -= n;
      setMontres((m) => Math.min(chemin.length, m + n));
    }
  });

  const changerSurface = (v: NomSurface) => {
    setNom(v);
    setEta(REGLAGES[v].eta[2]);
    setDepart(REGLAGES[v].depart);
  };

  const [etaMin, etaMax] = REGLAGES[nom].eta;
  const dansLeCadre = (w: Point) => w[0] >= bmin && w[0] <= bmax && w[1] >= bmin && w[1] <= bmax;

  return (
    <div className="visuel-corps">
      <Commandes>
        <Choix
          libelle="Surface de coût"
          valeur={nom}
          onChange={changerSurface}
          options={[
            { valeur: "logistique", libelle: "Entropie croisée (S2)" },
            { valeur: "vallee", libelle: "Vallée étroite" },
            { valeur: "deux_creux", libelle: "Deux creux" },
          ]}
        />
      </Commandes>
      <Scene3D
        libelle="Surface de coût en relief au-dessus du plan des poids (w₁, w₂), avec la trajectoire de la descente de gradient"
        initiale={{ lacet: -0.6, tangage: 0.62, zoom: 1 }}
        dessiner={(ctx, l, h, cam) => {
          dessinerSol(ctx, cam, l, h, p, SOL, { x: "w₁", y: "w₂", z: "L" });
          const elements: Element3D[] = [...elementsSurface(hauteurs, cam, l, h, (t) => couleurNiveau(p, t), { opacite: 0.9 })];
          const points = visibles.filter(dansLeCadre).map((w): [number, number, number] => [versScene(w[0]), versScene(w[1]), z(surface.f(w)) + 0.04]);
          elements.push(...elementsChemin(points, cam, l, h, p.texte, 2.5));
          points.forEach((pt, k) => {
            if (k % 4 === 0 && k < points.length - 1) elements.push(...elementBille(pt, cam, l, h, 3.2, p.texte));
          });
          const debut = points[0];
          const fin = points.at(-1);
          if (debut) elements.push(...elementBille(debut, cam, l, h, 7, p.surface, { contour: p.texte }));
          if (fin) elements.push(...elementBille(fin, cam, l, h, 8, p.danger, { contour: p.surface, tigeJusqua: SOL, tige: p.danger }));
          dessinerElements(ctx, elements);
        }}
      />
      <div className="curseurs">
        <Curseur libelle="Pas $\eta$" valeur={eta} min={etaMin} max={etaMax} pas={etaMax > 2 ? 0.1 : 0.01} onChange={setEta} />
      </div>
      <div className="boutons boutons--visuel">
        <button
          type="button"
          className="bouton"
          onClick={() => {
            const alea = hasard(graine.current++);
            const marge = 0.85;
            setDepart([bmin * marge + (bmax - bmin) * marge * alea(), bmin * marge + (bmax - bmin) * marge * alea()]);
          }}
        >
          Départ au hasard
        </button>
        <button type="button" className="bouton" onClick={() => setMontres(1)}>
          Rejouer
        </button>
      </div>
      <Mesures>
        <Mesure libelle="Pas effectués" valeur={`${visibles.length - 1} / ${PAS}`} />
        <Mesure libelle="Coût actuel $L(w)$" valeur={nombre(surface.f(dernier), 3)} ton="accent" />
        <Mesure libelle="$w$ actuel" valeur={`(${nombre(dernier[0])} ; ${nombre(dernier[1])})`} />
        {diverge && <Mesure libelle="Attention" valeur="la descente diverge" ton="alerte" />}
      </Mesures>
      <Note texte={REGLAGES[nom].note} />
    </div>
  );
}
