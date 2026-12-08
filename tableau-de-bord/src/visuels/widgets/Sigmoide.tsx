import { useRef, useState, type PointerEvent } from "react";
import { Bascule, Commandes, Curseur, Mesure, Mesures, Note, nombre } from "../commandes";
import { alpha, usePalette } from "../couleurs";
import { echelon, sigmoide } from "../modeles";
import { creerRepere, depuisPx, dessinerAxes, disque, tracerCourbe, versPx, type Repere } from "../plan2d";
import { positionPointeur, useToile } from "../toile";

/** σ(kz), sa dérivée et la tangente au point choisi ; on tire le point le long de la courbe. */
export default function Sigmoide() {
  const p = usePalette();
  const [k, setK] = useState(1);
  const [z0, setZ0] = useState(1);
  const [echelonVisible, setEchelonVisible] = useState(true);
  const [deriveeVisible, setDeriveeVisible] = useState(true);
  const repere = useRef<Repere | null>(null);
  const tire = useRef(false);

  const s = (z: number) => sigmoide(k * z);
  const ds = (z: number) => k * s(z) * (1 - s(z));
  const y0 = s(z0);
  const pente = ds(z0);

  const { ref } = useToile((ctx, l, h) => {
    const r = creerRepere(l, h, { xmin: -6, xmax: 6, ymin: -0.15, ymax: 1.15 }, [14, 16, 28, 40]);
    repere.current = r;
    dessinerAxes(ctx, r, p, { libelleX: "z" });
    if (echelonVisible) tracerCourbe(ctx, r, echelon, alpha(p.texteDoux, 0.7), 2, [6, 5]);
    if (deriveeVisible) tracerCourbe(ctx, r, ds, p.accent2, 2.2);
    tracerCourbe(ctx, r, s, p.accent, 3);
    // Tangente au point (z0, σ(kz0)).
    tracerCourbe(ctx, r, (z) => y0 + pente * (z - z0), alpha(p.classe1, 0.9), 1.8, [4, 4]);
    const [X, Y] = versPx(r, z0, y0);
    disque(ctx, X, Y, 12, alpha(p.accent, 0.18));
    disque(ctx, X, Y, 6.5, p.accent, p.surface, 2);
    if (deriveeVisible) {
      const [Xd, Yd] = versPx(r, z0, pente);
      if (pente <= 1.15) disque(ctx, Xd, Yd, 4.5, p.accent2, p.surface, 1.5);
    }
  });

  const deplacer = (e: PointerEvent<HTMLCanvasElement>) => {
    const r = repere.current;
    if (!r) return;
    const { x, y } = positionPointeur(e, e.currentTarget);
    const [z] = depuisPx(r, x, y);
    setZ0(Math.max(-6, Math.min(6, Math.round(z * 20) / 20)));
  };

  return (
    <div className="visuel-corps">
      <Commandes>
        <Bascule libelle="Échelon" coche={echelonVisible} onChange={setEchelonVisible} />
        <Bascule libelle="Dérivée $\sigma'$" coche={deriveeVisible} onChange={setDeriveeVisible} />
      </Commandes>
      <canvas
        ref={ref}
        className="toile toile--large toile--tirable"
        role="img"
        aria-label={`Courbe de la sigmoïde de raideur ${k}, point z = ${nombre(z0)}`}
        onPointerDown={(e) => {
          tire.current = true;
          e.currentTarget.setPointerCapture(e.pointerId);
          deplacer(e);
        }}
        onPointerMove={(e) => tire.current && deplacer(e)}
        onPointerUp={() => (tire.current = false)}
        onPointerCancel={() => (tire.current = false)}
      />
      <div className="curseurs">
        <Curseur libelle="Raideur $k$" valeur={k} min={0.25} max={12} pas={0.25} onChange={setK} />
        <Curseur libelle="Point $z$" valeur={z0} min={-6} max={6} pas={0.05} onChange={setZ0} />
      </div>
      <Mesures>
        <Mesure libelle="$\sigma(kz)$" valeur={nombre(y0, 3)} ton="accent" />
        <Mesure libelle="Pente $k\,\sigma(1 - \sigma)$" valeur={nombre(pente, 3)} />
        <Mesure libelle="Pente maximale (en $z = 0$)" valeur={nombre(k / 4, 3)} />
      </Mesures>
      <Note texte="La dérivée est maximale en $z = 0$ et vaut $1/4$ pour $k = 1$ : elle s'écrase dès que $|z|$ grandit (saturation). Quand $k$ grandit, $\sigma(kz)$ tend vers l'échelon, dont la dérivée est nulle presque partout : impossible d'apprendre par gradient avec l'échelon." />
    </div>
  );
}
