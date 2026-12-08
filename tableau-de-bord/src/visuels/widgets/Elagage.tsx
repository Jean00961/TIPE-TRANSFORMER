import { useMemo, useState } from "react";
import { Choix, Commandes, Curseur, Mesure, Mesures, Note, nombre } from "../commandes";
import { alpha, usePalette } from "../couleurs";
import { gaussien, hasard, masqueElagage, normeConservee } from "../modeles";
import { useToile } from "../toile";

const LIGNES = 10;
const COLONNES = 16;

/** Une matrice de poids qu'on élague : par plus petite valeur absolue ou au hasard. */
export default function Elagage() {
  const p = usePalette();
  const [taux, setTaux] = useState(0.5);
  const [mode, setMode] = useState<"magnitude" | "hasard">("magnitude");
  const poids = useMemo(() => {
    const alea = hasard(21);
    return Array.from({ length: LIGNES * COLONNES }, () => gaussien(alea) * 0.5);
  }, []);
  const garde = useMemo(() => masqueElagage(poids, taux, mode, 9), [poids, taux, mode]);
  const norme = normeConservee(poids, garde);
  const restants = garde.filter(Boolean).length;
  const wmax = Math.max(...poids.map(Math.abs));

  const { ref } = useToile((ctx, l, h) => {
    const hg = h * 0.66;
    const cellule = Math.min((l - 16) / COLONNES, (hg - 8) / LIGNES);
    const x0 = (l - cellule * COLONNES) / 2;
    poids.forEach((w, k) => {
      const i = Math.floor(k / COLONNES);
      const j = k % COLONNES;
      const X = x0 + j * cellule;
      const Y = 4 + i * cellule;
      if (garde[k]) {
        ctx.fillStyle = alpha(w >= 0 ? p.classe1 : p.classe0, 0.2 + 0.8 * (Math.abs(w) / wmax));
        ctx.fillRect(X + 1, Y + 1, cellule - 2, cellule - 2);
      } else {
        ctx.strokeStyle = alpha(p.texteDoux, 0.3);
        ctx.lineWidth = 1;
        ctx.strokeRect(X + 1.5, Y + 1.5, cellule - 3, cellule - 3);
      }
    });
    // Histogramme des |w| : gardés en couleur, retirés en gris.
    const haut = hg + 16;
    const bas = h - 18;
    const casiers = 24;
    const pleins = Array.from({ length: casiers }, () => [0, 0]);
    poids.forEach((w, k) => {
      const c = Math.min(casiers - 1, Math.floor((Math.abs(w) / wmax) * casiers));
      const casier = pleins[c];
      if (casier) casier[garde[k] ? 0 : 1] = (casier[garde[k] ? 0 : 1] ?? 0) + 1;
    });
    const maxi = Math.max(...pleins.map(([a, b]) => (a ?? 0) + (b ?? 0)), 1);
    const lb = (l - 32) / casiers;
    pleins.forEach(([a = 0, b = 0], c) => {
      const X = 16 + c * lb;
      const hb = ((bas - haut) * b) / maxi;
      const ha = ((bas - haut) * a) / maxi;
      ctx.fillStyle = alpha(p.texteDoux, 0.35);
      ctx.fillRect(X + 1, bas - hb, lb - 2, hb);
      ctx.fillStyle = p.accent;
      ctx.fillRect(X + 1, bas - hb - ha, lb - 2, ha);
    });
    ctx.fillStyle = p.texteDoux;
    ctx.font = "11px Inter, system-ui, sans-serif";
    ctx.textAlign = "left";
    ctx.fillText("|w| = 0", 16, h - 4);
    ctx.textAlign = "right";
    ctx.fillText("|w| max", l - 16, h - 4);
  });

  return (
    <div className="visuel-corps">
      <Commandes>
        <Choix
          libelle="Critère"
          valeur={mode}
          onChange={setMode}
          options={[
            { valeur: "magnitude", libelle: "Plus petits $|w|$" },
            { valeur: "hasard", libelle: "Au hasard" },
          ]}
        />
      </Commandes>
      <canvas ref={ref} className="toile toile--large" role="img" aria-label={`Matrice ${LIGNES}×${COLONNES} élaguée à ${Math.round(taux * 100)} %`} />
      <div className="curseurs">
        <Curseur libelle="Part des poids retirés" valeur={taux} min={0} max={0.95} pas={0.05} onChange={setTaux} format={(v) => `${Math.round(v * 100)} %`} />
      </div>
      <Mesures>
        <Mesure libelle="Poids restants" valeur={`${restants} / ${poids.length}`} />
        <Mesure libelle="Part de $\|W\|^2$ conservée" valeur={`${nombre(norme * 100, 1)} %`} ton={norme > 0.8 ? "ok" : "alerte"} />
      </Mesures>
      <Note texte="Les poids proches de zéro pèsent peu : retirer la moitié des plus petits garde l'essentiel de la norme, alors qu'un élagage au hasard en perd autant qu'il retire de poids. Reste à vérifier sur la précision du réseau : c'est l'objet des expériences." />
    </div>
  );
}
