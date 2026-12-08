import { useMemo, useState } from "react";
import { Choix, Commandes, Curseur, Mesure, Mesures, Note, nombre } from "../commandes";
import { alpha, usePalette } from "../couleurs";
import { ecartsParCouche } from "../modeles";
import { creerRepere, dessinerAxes, disque, versPx } from "../plan2d";
import { useToile } from "../toile";

const LARGEUR = 48;
const LOT = 128;

type Preset = "petit" | "xavier" | "he" | "grand";
const FACTEURS: Record<Preset, number> = { petit: 0.5, xavier: 1, he: Math.SQRT2, grand: 2 };

/** Écart-type des activations couche après couche d'un réseau ReLU profond, selon l'échelle des poids. */
export default function InitHe() {
  const p = usePalette();
  const [facteur, setFacteur] = useState(Math.SQRT2);
  const [profondeur, setProfondeur] = useState(20);

  const courant = useMemo(() => ecartsParCouche(profondeur, LARGEUR, facteur, LOT, 4), [profondeur, facteur]);
  const reference = useMemo(() => ecartsParCouche(profondeur, LARGEUR, Math.SQRT2, LOT, 4), [profondeur]);

  const preset = (Object.keys(FACTEURS) as Preset[]).find((k) => Math.abs(FACTEURS[k] - facteur) < 1e-3);
  const derniere = courant.at(-1) ?? 0;

  const { ref } = useToile((ctx, l, h) => {
    const r = creerRepere(l, h, { xmin: 0.5, xmax: profondeur + 0.5, ymin: -7, ymax: 5 }, [14, 16, 30, 40]);
    dessinerAxes(ctx, r, p, { libelleX: "couche", libelleY: "log₁₀ écart-type" });
    const tracer = (valeurs: number[], couleur: string, epaisseur: number, points: boolean) => {
      ctx.strokeStyle = couleur;
      ctx.lineWidth = epaisseur;
      ctx.lineJoin = "round";
      ctx.beginPath();
      valeurs.forEach((v, k) => {
        const [X, Y] = versPx(r, k + 1, Math.max(-7, Math.min(5, Math.log10(Math.max(v, 1e-12)))));
        if (k === 0) ctx.moveTo(X, Y);
        else ctx.lineTo(X, Y);
      });
      ctx.stroke();
      if (points) {
        valeurs.forEach((v, k) => {
          const [X, Y] = versPx(r, k + 1, Math.max(-7, Math.min(5, Math.log10(Math.max(v, 1e-12)))));
          disque(ctx, X, Y, 3.5, couleur, p.surface, 1.5);
        });
      }
    };
    if (preset !== "he") tracer(reference, alpha(p.ok, 0.55), 2, false);
    tracer(courant, p.accent, 2.8, true);
    if (preset !== "he") {
      ctx.fillStyle = p.ok;
      ctx.font = "600 12px Inter, system-ui, sans-serif";
      const [X, Y] = versPx(r, profondeur, Math.log10(Math.max(reference.at(-1) ?? 1, 1e-12)));
      ctx.textAlign = "right";
      ctx.fillText("He", X, Y - 10);
    }
  });

  // Verdict sur le rapport entre la dernière et la première couche.
  const rapport = derniere / Math.max(courant[0] ?? 1, 1e-300);
  const verdict = rapport < 1e-2 ? "s'éteint" : rapport > 1e2 ? "explose" : "reste stable";

  return (
    <div className="visuel-corps">
      <Commandes>
        <Choix
          libelle="Échelle des poids"
          valeur={preset ?? ("" as Preset)}
          onChange={(v) => setFacteur(FACTEURS[v])}
          options={[
            { valeur: "petit", libelle: "Trop petit" },
            { valeur: "xavier", libelle: "Xavier $1/d$" },
            { valeur: "he", libelle: "He $2/d$" },
            { valeur: "grand", libelle: "Trop grand" },
          ]}
        />
      </Commandes>
      <canvas ref={ref} className="toile toile--large" role="img" aria-label={`Écart-type des activations sur ${profondeur} couches ReLU : le signal ${verdict}`} />
      <div className="curseurs">
        <Curseur
          libelle="Variance des poids $c/d$, $c =$"
          valeur={facteur * facteur}
          min={0.1}
          max={5}
          pas={0.05}
          onChange={(v) => setFacteur(Math.sqrt(v))}
        />
        <Curseur libelle="Profondeur" valeur={profondeur} min={2} max={40} pas={1} onChange={setProfondeur} format={(v) => `${v} couches`} />
      </div>
      <Mesures>
        <Mesure libelle="Écart-type en sortie" valeur={derniere < 1e-3 || derniere > 1e3 ? derniere.toExponential(1).replace(".", ",") : nombre(derniere, 3)} ton="accent" />
        <Mesure libelle="Le signal" valeur={verdict} ton={verdict === "reste stable" ? "ok" : "alerte"} />
      </Mesures>
      <Note texte={`Réseau de ${LARGEUR} neurones par couche, ReLU, ${LOT} entrées gaussiennes. Chaque couche multiplie la variance par environ $c/2$ (ReLU coupe la moitié du signal) : seule $c = 2$, l'initialisation de He, la garde constante. En dessous, le signal s'éteint ; au-dessus, il explose — et les gradients font de même en sens inverse.`} />
    </div>
  );
}
