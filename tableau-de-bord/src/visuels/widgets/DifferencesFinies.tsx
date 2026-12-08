import { useMemo, useState } from "react";
import { Choix, Commandes, Curseur, Mesure, Mesures, Note } from "../commandes";
import { alpha, usePalette } from "../couleurs";
import { deriveeTest, differenceAvant, differenceCentree, fonctionTest } from "../modeles";
import { creerRepere, dessinerAxes, disque, tracerCourbe, versPx } from "../plan2d";
import { useToile } from "../toile";

const exposant = (v: number) => {
  if (v === 0) return "0";
  const e = Math.floor(Math.log10(Math.abs(v)));
  const m = v / 10 ** e;
  return `${m.toFixed(1).replace(".", ",")}·10${String(e).replace("-", "⁻").replace(/\d/g, (c) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[Number(c)] ?? c)}`;
};

/** Sécante contre tangente, et l'erreur réelle des différences finies selon ε, en flottants 64 bits. */
export default function DifferencesFinies() {
  const p = usePalette();
  const [logEps, setLogEps] = useState(-0.5);
  const [w0, setW0] = useState(0.6);
  const [mode, setMode] = useState<"centree" | "avant">("centree");
  const eps = 10 ** logEps;
  const exacte = deriveeTest(w0);
  const centree = differenceCentree(fonctionTest, w0, eps);
  const avant = differenceAvant(fonctionTest, w0, eps);
  const approx = mode === "centree" ? centree : avant;

  const courbes = useMemo(() => {
    const n = 220;
    const plancher = -17;
    const err = (v: number) => Math.max(plancher, Math.log10(Math.abs(v - exacte) || 10 ** plancher));
    return Array.from({ length: n + 1 }, (_, k) => {
      const le = -13 + (13 * k) / n;
      const e = 10 ** le;
      return { le, c: err(differenceCentree(fonctionTest, w0, e)), a: err(differenceAvant(fonctionTest, w0, e)) };
    });
  }, [w0, exacte]);

  const gauche = useToile((ctx, l, h) => {
    const r = creerRepere(l, h, { xmin: -2.6, xmax: 2.6, ymin: -1.4, ymax: 3.2 }, [14, 14, 28, 36]);
    dessinerAxes(ctx, r, p, { libelleX: "w", libelleY: "f(w)" });
    tracerCourbe(ctx, r, fonctionTest, p.accent, 3);
    const f0 = fonctionTest(w0);
    tracerCourbe(ctx, r, (w) => f0 + exacte * (w - w0), alpha(p.ok, 0.95), 2, [6, 4]);
    const a = mode === "centree" ? w0 - eps : w0;
    const b = w0 + eps;
    const fa = fonctionTest(a);
    const pente = approx;
    tracerCourbe(ctx, r, (w) => fa + pente * (w - a), p.classe1, 2.2);
    for (const w of mode === "centree" ? [a, b] : [b]) {
      const [X, Y] = versPx(r, w, fonctionTest(w));
      disque(ctx, X, Y, 5, p.classe1, p.surface, 1.5);
    }
    const [X0, Y0] = versPx(r, w0, f0);
    disque(ctx, X0, Y0, 6, p.ok, p.surface, 2);
  });

  const droite = useToile((ctx, l, h) => {
    const r = creerRepere(l, h, { xmin: -13, xmax: 0, ymin: -17, ymax: 1 }, [14, 14, 28, 36]);
    dessinerAxes(ctx, r, p, { libelleX: "log₁₀ ε", libelleY: "log₁₀ erreur" });
    const tracer = (cle: "c" | "a", couleur: string, epaisseur: number) => {
      ctx.save();
      ctx.strokeStyle = couleur;
      ctx.lineWidth = epaisseur;
      ctx.lineJoin = "round";
      ctx.beginPath();
      courbes.forEach((pt, k) => {
        const [X, Y] = versPx(r, pt.le, pt[cle]);
        if (k === 0) ctx.moveTo(X, Y);
        else ctx.lineTo(X, Y);
      });
      ctx.stroke();
      ctx.restore();
    };
    tracer("a", mode === "avant" ? p.classe1 : alpha(p.classe1, 0.35), mode === "avant" ? 2.6 : 1.6);
    tracer("c", mode === "centree" ? p.accent : alpha(p.accent, 0.35), mode === "centree" ? 2.6 : 1.6);
    const errCourante = Math.max(-17, Math.log10(Math.abs(approx - exacte) || 1e-17));
    const [X, Y] = versPx(r, logEps, errCourante);
    ctx.save();
    ctx.setLineDash([3, 4]);
    ctx.strokeStyle = alpha(p.texteDoux, 0.7);
    const [, Yh] = versPx(r, 0, 1);
    const [, Yb] = versPx(r, 0, -17);
    ctx.beginPath();
    ctx.moveTo(X, Yh);
    ctx.lineTo(X, Yb);
    ctx.stroke();
    ctx.restore();
    disque(ctx, X, Y, 6, mode === "centree" ? p.accent : p.classe1, p.surface, 2);
    // Légende dans le coin haut gauche, toujours vide (l'erreur d'arrondi y reste sous 10⁻²).
    ctx.font = "600 12px Inter, system-ui, sans-serif";
    ctx.textBaseline = "middle";
    const legende = (texte: string, couleur: string, y: number) => {
      const [X1, Y1] = versPx(r, -12.6, y);
      ctx.fillStyle = couleur;
      ctx.fillRect(X1, Y1 - 1.5, 18, 3);
      ctx.fillText(texte, X1 + 24, Y1);
    };
    legende("centrée", p.accent, 0);
    legende("avant", p.classe1, -1.5);
  });

  return (
    <div className="visuel-corps">
      <Commandes>
        <Choix
          libelle="Formule"
          valeur={mode}
          onChange={setMode}
          options={[
            { valeur: "centree", libelle: "Centrée $\\frac{f(w+\\varepsilon) - f(w-\\varepsilon)}{2\\varepsilon}$" },
            { valeur: "avant", libelle: "Avant $\\frac{f(w+\\varepsilon) - f(w)}{\\varepsilon}$" },
          ]}
        />
      </Commandes>
      <div className="toiles-cote">
        <canvas ref={gauche.ref} className="toile toile--moyenne" role="img" aria-label="Courbe de f, sa tangente exacte et la sécante des différences finies" />
        <canvas ref={droite.ref} className="toile toile--moyenne" role="img" aria-label="Erreur des différences finies centrée et avant selon epsilon, en échelle logarithmique" />
      </div>
      <div className="curseurs">
        <Curseur libelle="$\varepsilon$" valeur={logEps} min={-13} max={-0.2} pas={0.1} onChange={setLogEps} format={(v) => exposant(10 ** v)} />
        <Curseur libelle="Point $w$" valeur={w0} min={-2} max={2} pas={0.05} onChange={setW0} />
      </div>
      <Mesures>
        <Mesure libelle="Dérivée exacte" valeur={exacte.toPrecision(12).replace(".", ",")} ton="ok" />
        <Mesure libelle="Approximation" valeur={approx.toPrecision(12).replace(".", ",")} ton="accent" />
        <Mesure libelle="Erreur absolue" valeur={exposant(Math.abs(approx - exacte))} />
      </Mesures>
      <Note texte="À droite, de vrais calculs en flottants 64 bits. En partant de la droite, l'erreur baisse avec une pente 2 pour la formule centrée (erreur en $\varepsilon^2$), 1 pour la formule avant (erreur en $\varepsilon$). Pour $\varepsilon$ trop petit, la soustraction de deux nombres presque égaux perd ses chiffres : l'erreur d'arrondi, en $10^{-16}/\varepsilon$, remonte. D'où $\varepsilon \approx 10^{-5}$ en pratique pour la formule centrée." />
    </div>
  );
}
