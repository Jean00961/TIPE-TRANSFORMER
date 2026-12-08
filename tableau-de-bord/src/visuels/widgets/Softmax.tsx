import { useRef, useState, type PointerEvent } from "react";
import { Commandes, Curseur, Mesure, Mesures, Note, nombre } from "../commandes";
import { alpha, usePalette } from "../couleurs";
import { softmax } from "../modeles";
import { positionPointeur, useToile } from "../toile";

const MOTS = ["chat", "chien", "table", "lune", "pomme"];
const ZMAX = 5;

/** Scores (qu'on tire à la souris) transformés en probabilités par softmax(z / T). */
export default function Softmax() {
  const p = usePalette();
  const [scores, setScores] = useState([2.4, 1.6, -0.5, -1.8, 0.4]);
  const [logT, setLogT] = useState(0);
  const T = 10 ** logT;
  const probas = softmax(scores, T);
  const tire = useRef<number | null>(null);
  const geometrie = useRef({ largeur: 0, hauteur: 0 });

  const panneau = (l: number) => {
    const moitie = l / 2;
    const n = MOTS.length;
    const largeurBarre = Math.min(46, (moitie - 40) / n - 10);
    return { moitie, n, largeurBarre, x: (k: number, decalage: number) => decalage + 24 + k * ((moitie - 36) / n) + ((moitie - 36) / n - largeurBarre) / 2 };
  };

  const { ref } = useToile((ctx, l, h) => {
    geometrie.current = { largeur: l, hauteur: h };
    const { moitie, largeurBarre, x } = panneau(l);
    const haut = 30;
    const bas = h - 30;
    const zero = (haut + bas) / 2;
    const echelleZ = (bas - haut) / 2 / ZMAX;
    ctx.font = "600 12px Inter, system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillStyle = p.texteDoux;
    ctx.fillText("scores z (à tirer)", moitie / 2, 16);
    ctx.fillText(`probabilités softmax(z / T)`, moitie + moitie / 2, 16);
    ctx.strokeStyle = alpha(p.texteDoux, 0.5);
    ctx.beginPath();
    ctx.moveTo(16, zero);
    ctx.lineTo(moitie - 8, zero);
    ctx.moveTo(moitie + 16, bas);
    ctx.lineTo(l - 8, bas);
    ctx.stroke();
    ctx.strokeStyle = alpha(p.texteDoux, 0.2);
    ctx.beginPath();
    ctx.moveTo(moitie, haut - 10);
    ctx.lineTo(moitie, h - 6);
    ctx.stroke();
    const imax = probas.indexOf(Math.max(...probas));
    scores.forEach((z, k) => {
      const X = x(k, 0);
      const Y = zero - z * echelleZ;
      ctx.fillStyle = z >= 0 ? p.accent : alpha(p.accent, 0.55);
      ctx.beginPath();
      ctx.roundRect(X, Math.min(Y, zero), largeurBarre, Math.abs(zero - Y) || 1, 4);
      ctx.fill();
      ctx.fillStyle = p.texte;
      ctx.fillText(nombre(z, 1), X + largeurBarre / 2, z >= 0 ? Y - 6 : Y + 14);
      ctx.fillStyle = p.texteDoux;
      ctx.fillText(MOTS[k] ?? "", X + largeurBarre / 2, h - 10);
      const q = probas[k] ?? 0;
      const X2 = x(k, moitie);
      const Yq = bas - q * (bas - haut - 14);
      ctx.fillStyle = k === imax ? p.classe1 : alpha(p.classe1, 0.55);
      ctx.beginPath();
      ctx.roundRect(X2, Yq, largeurBarre, bas - Yq || 1, 4);
      ctx.fill();
      ctx.fillStyle = p.texte;
      ctx.fillText(`${Math.round(q * 100)} %`, X2 + largeurBarre / 2, Yq - 6);
      ctx.fillStyle = p.texteDoux;
      ctx.fillText(MOTS[k] ?? "", X2 + largeurBarre / 2, h - 10);
    });
  });

  const regler = (e: PointerEvent<HTMLCanvasElement>, debut: boolean) => {
    const { x, y } = positionPointeur(e, e.currentTarget);
    const { largeur, hauteur } = geometrie.current;
    const { moitie, n, largeurBarre, x: xb } = panneau(largeur);
    if (debut) {
      tire.current = null;
      if (x > moitie) return;
      for (let k = 0; k < n; k++) {
        const X = xb(k, 0);
        if (x >= X - 8 && x <= X + largeurBarre + 8) tire.current = k;
      }
      if (tire.current === null) return;
      e.currentTarget.setPointerCapture(e.pointerId);
    }
    const k = tire.current;
    if (k === null) return;
    const haut = 30;
    const bas = hauteur - 30;
    const zero = (haut + bas) / 2;
    const z = Math.max(-ZMAX, Math.min(ZMAX, (zero - y) / ((bas - haut) / 2 / ZMAX)));
    setScores((s) => s.map((v, i) => (i === k ? Math.round(z * 10) / 10 : v)));
  };

  const entropie = -probas.reduce((s, q) => s + (q > 0 ? q * Math.log2(q) : 0), 0);

  return (
    <div className="visuel-corps">
      <Commandes>
        <button type="button" className="bouton" onClick={() => setScores([2.4, 1.6, -0.5, -1.8, 0.4])}>
          Scores de départ
        </button>
        <button type="button" className="bouton" onClick={() => setScores((s) => s.map((v) => v + 1))}>
          Ajouter 1 à tous les scores
        </button>
      </Commandes>
      <canvas
        ref={ref}
        className="toile toile--large toile--tirable"
        role="img"
        aria-label={`Softmax à la température ${nombre(T)} : ${MOTS.map((m, k) => `${m} ${Math.round((probas[k] ?? 0) * 100)} %`).join(", ")}`}
        onPointerDown={(e) => regler(e, true)}
        onPointerMove={(e) => tire.current !== null && regler(e, false)}
        onPointerUp={() => (tire.current = null)}
        onPointerCancel={() => (tire.current = null)}
      />
      <div className="curseurs">
        <Curseur libelle="Température $T$" valeur={logT} min={-1.3} max={1} pas={0.02} onChange={setLogT} format={(v) => nombre(10 ** v, 2)} />
      </div>
      <Mesures>
        <Mesure libelle="Somme des probabilités" valeur={nombre(probas.reduce((a, b) => a + b, 0), 3)} ton="ok" />
        <Mesure libelle="Entropie" valeur={`${nombre(entropie, 2)} bit${entropie >= 2 ? "s" : ""}`} ton="accent" />
      </Mesures>
      <Note texte="Ajouter la même constante à tous les scores ne change rien : softmax ne voit que les écarts (c'est pourquoi on soustrait le max pour éviter les débordements). Petite température : presque tout va au plus grand score. Grande température : la distribution s'aplatit." />
    </div>
  );
}
