import { useRef, useState, type PointerEvent } from "react";
import { Choix, Commandes, Curseur, Mesure, Mesures, Note, nombre } from "../commandes";
import { alpha, couleurProba, usePalette } from "../couleurs";
import { echelon, porteLogique, sigmoide, type Porte } from "../modeles";
import { creerRepere, depuisPx, dessinerAxes, dessinerPoints, disque, fleche, peindreChamp, tracerDroite, versPx, type Repere } from "../plan2d";
import { positionPointeur, useToile } from "../toile";

const ECHELLE_FLECHE = 0.22;

/** Un neurone à deux entrées : la droite w·x + b = 0, qu'on règle aux curseurs ou en tirant la flèche w. */
export default function Neurone() {
  const p = usePalette();
  const [porte, setPorte] = useState<Porte>("ET");
  const [w, setW] = useState<[number, number]>([1, 1]);
  const [b, setB] = useState(-0.5);
  const [lisse, setLisse] = useState<"echelon" | "sigmoide">("echelon");
  const repere = useRef<Repere | null>(null);
  const tire = useRef(false);

  const jeu = porteLogique(porte);
  const sortie = (x: [number, number]) => w[0] * x[0] + w[1] * x[1] + b;
  const erreurs = jeu.x.map((x, i) => echelon(sortie(x)) !== jeu.y[i]);
  const justes = erreurs.filter((e) => !e).length;

  // Pied de la flèche : projection du centre des données (0,5 ; 0,5) sur la droite.
  const norme2 = w[0] * w[0] + w[1] * w[1];
  const pied: [number, number] =
    norme2 > 1e-9
      ? [0.5 - (sortie([0.5, 0.5]) * w[0]) / norme2, 0.5 - (sortie([0.5, 0.5]) * w[1]) / norme2]
      : [0.5, 0.5];
  const bout: [number, number] = [pied[0] + ECHELLE_FLECHE * w[0], pied[1] + ECHELLE_FLECHE * w[1]];

  const { ref } = useToile((ctx, l, h) => {
    const r = creerRepere(l, h, { xmin: -0.6, xmax: 1.6, ymin: -0.6, ymax: 1.6 }, [12, 12, 26, 34], true);
    repere.current = r;
    peindreChamp(ctx, r, (x, y) => {
      const z = w[0] * x + w[1] * y + b;
      return couleurProba(p, lisse === "echelon" ? echelon(z) : sigmoide(4 * z), lisse === "echelon" ? 0.55 : 0.85);
    });
    dessinerAxes(ctx, r, p, { libelleX: "x₁", libelleY: "x₂", quadrillage: false });
    tracerDroite(ctx, r, w[0], w[1], b, p.texte, 2.5);
    dessinerPoints(ctx, r, p, jeu.x, jeu.y, { rayon: 9, erreurs });
    const [X1, Y1] = versPx(r, ...pied);
    const [X2, Y2] = versPx(r, ...bout);
    fleche(ctx, X1, Y1, X2, Y2, p.accent, 3);
    disque(ctx, X2, Y2, 7, alpha(p.accent, 0.25));
    ctx.fillStyle = p.accent;
    ctx.font = "600 13px Inter, system-ui, sans-serif";
    ctx.fillText("w", X2 + 10, Y2 - 6);
  });

  const deplacer = (e: PointerEvent<HTMLCanvasElement>) => {
    const r = repere.current;
    if (!r || !tire.current) return;
    const { x, y } = positionPointeur(e, e.currentTarget);
    const [mx, my] = depuisPx(r, x, y);
    const nw: [number, number] = [(mx - pied[0]) / ECHELLE_FLECHE, (my - pied[1]) / ECHELLE_FLECHE];
    const borne = (v: number) => Math.max(-3, Math.min(3, v));
    const w2: [number, number] = [borne(nw[0]), borne(nw[1])];
    setW(w2);
    // La droite pivote autour du pied de la flèche.
    setB(Math.max(-3, Math.min(3, -(w2[0] * pied[0] + w2[1] * pied[1]))));
  };

  return (
    <div className="visuel-corps">
      <Commandes>
        <Choix
          libelle="Fonction logique"
          valeur={porte}
          onChange={setPorte}
          options={[
            { valeur: "ET", libelle: "ET" },
            { valeur: "OU", libelle: "OU" },
            { valeur: "XOR", libelle: "XOR" },
          ]}
        />
        <Choix
          libelle="Activation"
          valeur={lisse}
          onChange={setLisse}
          options={[
            { valeur: "echelon", libelle: "Échelon" },
            { valeur: "sigmoide", libelle: "Sigmoïde" },
          ]}
        />
      </Commandes>
      <canvas
        ref={ref}
        className="toile toile--carree toile--tirable"
        role="img"
        aria-label={`Plan des entrées de ${porte}, droite w·x + b = 0 avec w = (${nombre(w[0])}, ${nombre(w[1])}) et b = ${nombre(b)}`}
        onPointerDown={(e) => {
          const r = repere.current;
          if (!r) return;
          const { x, y } = positionPointeur(e, e.currentTarget);
          const [X2, Y2] = versPx(r, ...bout);
          if (Math.hypot(x - X2, y - Y2) < 22) {
            tire.current = true;
            e.currentTarget.setPointerCapture(e.pointerId);
          }
        }}
        onPointerMove={deplacer}
        onPointerUp={() => (tire.current = false)}
        onPointerCancel={() => (tire.current = false)}
      />
      <div className="curseurs">
        <Curseur libelle="$w_1$" valeur={w[0]} min={-3} max={3} pas={0.05} onChange={(v) => setW([v, w[1]])} />
        <Curseur libelle="$w_2$" valeur={w[1]} min={-3} max={3} pas={0.05} onChange={(v) => setW([w[0], v])} />
        <Curseur libelle="$b$" valeur={b} min={-3} max={3} pas={0.05} onChange={setB} />
      </div>
      <Mesures>
        <Mesure libelle="Points bien classés" valeur={`${justes} / 4`} ton={justes === 4 ? "ok" : "alerte"} />
        <Mesure libelle="Droite" valeur={`${nombre(w[0])} x₁ + ${nombre(w[1])} x₂ + ${nombre(b)} = 0`} />
      </Mesures>
      <Note
        texte={
          porte === "XOR"
            ? "Aucun réglage ne classe les 4 points de XOR : 3 sur 4 au mieux. Une seule droite ne suffit pas."
            : "Tirez la pointe de la flèche : la droite pivote autour de son pied. Le vecteur $w$ est perpendiculaire à la droite et pointe vers la zone où le neurone répond 1."
        }
      />
    </div>
  );
}
