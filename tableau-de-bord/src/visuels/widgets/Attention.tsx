import { useMemo, useRef, useState, type PointerEvent } from "react";
import { Bascule, Commandes, Curseur, Mesure, Mesures, Note, nombre } from "../commandes";
import { alpha, melanger, css, usePalette } from "../couleurs";
import { poidsAttention } from "../modeles";
import { positionPointeur, useToile } from "../toile";

const PHRASE = "le petit chat mange la souris grise";
const MAX_MOTS = 10;

/** La matrice softmax(QKᵀ/√d_k) d'une phrase qu'on écrit soi-même, avec ou sans masque causal. */
export default function Attention() {
  const p = usePalette();
  const [phrase, setPhrase] = useState(PHRASE);
  const [causal, setCausal] = useState(true);
  const [logT, setLogT] = useState(0);
  const [graine, setGraine] = useState(2);
  const [survol, setSurvol] = useState<[number, number] | null>(null);
  const geometrie = useRef({ x0: 0, y0: 0, cellule: 0 });

  const mots = useMemo(
    () =>
      phrase
        .split(/\s+/)
        .map((m) => m.trim())
        .filter(Boolean)
        .slice(0, MAX_MOTS),
    [phrase],
  );
  const T = 10 ** logT;
  const A = useMemo(() => (mots.length ? poidsAttention(mots, { causal, temperature: T, graine }) : []), [mots, causal, T, graine]);

  const { ref } = useToile((ctx, l, h) => {
    const n = mots.length;
    if (n === 0) return;
    ctx.font = "13px Inter, system-ui, sans-serif";
    const marge = Math.min(110, Math.max(...mots.map((m) => ctx.measureText(m).width)) + 18);
    const cellule = Math.min((l - marge - 8) / n, (h - marge - 8) / n);
    const x0 = marge;
    const y0 = 8;
    geometrie.current = { x0, y0, cellule };
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        const a = A[i]?.[j] ?? 0;
        const masque = causal && j > i;
        const X = x0 + j * cellule;
        const Y = y0 + i * cellule;
        ctx.fillStyle = masque ? alpha(p.texteDoux, 0.06) : css(melanger(p.surface2, p.accent, Math.sqrt(a)));
        ctx.fillRect(X + 1, Y + 1, cellule - 2, cellule - 2);
        if (survol && survol[0] === i && survol[1] === j) {
          ctx.strokeStyle = p.classe1;
          ctx.lineWidth = 2.5;
          ctx.strokeRect(X + 1.5, Y + 1.5, cellule - 3, cellule - 3);
        }
        if (cellule > 34 && !masque) {
          ctx.fillStyle = Math.sqrt(a) > 0.55 ? p.surface : p.texte;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.font = "11px Inter, system-ui, sans-serif";
          ctx.fillText(a.toFixed(2).replace(".", ","), X + cellule / 2, Y + cellule / 2);
        }
      }
    }
    ctx.font = "13px Inter, system-ui, sans-serif";
    ctx.fillStyle = p.texte;
    mots.forEach((m, k) => {
      const actif = survol && (survol[0] === k || survol[1] === k);
      ctx.font = `${actif ? "700" : "400"} 13px Inter, system-ui, sans-serif`;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillStyle = survol && survol[0] === k ? p.classe1 : p.texte;
      ctx.fillText(m, x0 - 8, y0 + (k + 0.5) * cellule);
      ctx.save();
      ctx.translate(x0 + (k + 0.5) * cellule, y0 + n * cellule + 8);
      ctx.rotate(-Math.PI / 4);
      ctx.textAlign = "right";
      ctx.fillStyle = survol && survol[1] === k ? p.classe1 : p.texte;
      ctx.fillText(m, 0, 0);
      ctx.restore();
    });
  });

  const survoler = (e: PointerEvent<HTMLCanvasElement>) => {
    const { x, y } = positionPointeur(e, e.currentTarget);
    const { x0, y0, cellule } = geometrie.current;
    const j = Math.floor((x - x0) / cellule);
    const i = Math.floor((y - y0) / cellule);
    if (cellule > 0 && i >= 0 && j >= 0 && i < mots.length && j < mots.length) setSurvol([i, j]);
    else setSurvol(null);
  };

  const cible = survol ? (A[survol[0]]?.[survol[1]] ?? 0) : null;

  return (
    <div className="visuel-corps">
      <label className="champ">
        <span className="champ__libelle">Phrase (jusqu'à {MAX_MOTS} mots)</span>
        <input className="champ__saisie" value={phrase} onChange={(e) => setPhrase(e.target.value)} spellCheck={false} />
      </label>
      <Commandes>
        <Bascule libelle="Masque causal (on ne regarde pas l'avenir)" coche={causal} onChange={setCausal} />
        <button type="button" className="bouton" onClick={() => setGraine((g) => g + 1)}>
          Autres poids aléatoires
        </button>
      </Commandes>
      <canvas
        ref={ref}
        className="toile toile--carree toile--attention"
        role="img"
        aria-label={`Matrice d'attention de ${mots.length} mots${causal ? " avec masque causal" : ""}`}
        onPointerMove={survoler}
        onPointerDown={survoler}
        onPointerLeave={() => setSurvol(null)}
      />
      <div className="curseurs">
        <Curseur libelle="Température (multiplie $\sqrt{d_k}$)" valeur={logT} min={-1} max={1} pas={0.02} onChange={setLogT} format={(v) => nombre(10 ** v, 2)} />
      </div>
      <Mesures>
        <Mesure
          libelle="Case survolée"
          valeur={survol && cible !== null ? `« ${mots[survol[0]]} » regarde « ${mots[survol[1]]} » : ${nombre(cible, 3)}` : "survolez une case"}
          ton="accent"
        />
        <Mesure libelle="Chaque ligne somme à" valeur="1" ton="ok" />
      </Mesures>
      <Note texte="Ligne $i$ : comment le mot $i$ répartit son attention sur les mots $j$. Ici $W_Q$ et $W_K$ sont tirées au hasard (avec un encodage de position sinusoïdal) : la mécanique est exacte, mais le motif n'a pas de sens tant que le modèle n'a pas appris. Le masque causal met $-\infty$ au-dessus de la diagonale avant le softmax." />
    </div>
  );
}
