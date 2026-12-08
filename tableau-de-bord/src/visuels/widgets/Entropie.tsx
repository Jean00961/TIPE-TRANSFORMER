import { useRef, useState, type PointerEvent } from "react";
import { Choix, Commandes, Curseur, Mesure, Mesures, Note, nombre } from "../commandes";
import { alpha, usePalette } from "../couleurs";
import { creerRepere, depuisPx, dessinerAxes, disque, tracerCourbe, versPx, type Repere } from "../plan2d";
import { positionPointeur, useToile } from "../toile";

/** Les deux branches de l'entropie croisée binaire, la perte et le gradient p − y au point choisi. */
export default function Entropie() {
  const p = usePalette();
  const [q, setQ] = useState(0.3);
  const [y, setY] = useState<"1" | "0">("1");
  const repere = useRef<Repere | null>(null);
  const tire = useRef(false);

  const cible = y === "1" ? 1 : 0;
  const perte = cible === 1 ? -Math.log(q) : -Math.log(1 - q);
  const gradient = q - cible;

  const { ref } = useToile((ctx, l, h) => {
    const r = creerRepere(l, h, { xmin: 0, xmax: 1, ymin: 0, ymax: 4.2 }, [14, 16, 28, 40]);
    repere.current = r;
    dessinerAxes(ctx, r, p, { libelleX: "p", libelleY: "perte" });
    const actif1 = cible === 1;
    tracerCourbe(ctx, r, (x) => -Math.log(x), actif1 ? p.classe1 : alpha(p.classe1, 0.3), actif1 ? 3 : 2);
    tracerCourbe(ctx, r, (x) => -Math.log(1 - x), !actif1 ? p.classe0 : alpha(p.classe0, 0.3), !actif1 ? 3 : 2);
    const [X, Y] = versPx(r, q, Math.min(perte, 4.2));
    const [, Y0] = versPx(r, q, 0);
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = alpha(p.texteDoux, 0.7);
    ctx.beginPath();
    ctx.moveTo(X, Y0);
    ctx.lineTo(X, Y);
    ctx.stroke();
    ctx.restore();
    const couleur = actif1 ? p.classe1 : p.classe0;
    disque(ctx, X, Y, 12, alpha(couleur, 0.2));
    disque(ctx, X, Y, 6.5, couleur, p.surface, 2);
    ctx.font = "600 12px Inter, system-ui, sans-serif";
    ctx.fillStyle = p.classe1;
    const [Xa, Ya] = versPx(r, 0.06, 3.6);
    ctx.fillText("y = 1 : −ln p", Xa, Ya);
    ctx.fillStyle = p.classe0;
    ctx.textAlign = "right";
    const [Xb, Yb] = versPx(r, 0.97, 3.6);
    ctx.fillText("y = 0 : −ln(1 − p)", Xb, Yb);
    ctx.textAlign = "left";
  });

  const deplacer = (e: PointerEvent<HTMLCanvasElement>) => {
    const r = repere.current;
    if (!r) return;
    const { x, y: py } = positionPointeur(e, e.currentTarget);
    const [v] = depuisPx(r, x, py);
    setQ(Math.max(0.01, Math.min(0.99, Math.round(v * 100) / 100)));
  };

  return (
    <div className="visuel-corps">
      <Commandes>
        <Choix
          libelle="Vraie classe"
          valeur={y}
          onChange={setY}
          options={[
            { valeur: "1", libelle: "Vraie classe $y = 1$" },
            { valeur: "0", libelle: "Vraie classe $y = 0$" },
          ]}
        />
      </Commandes>
      <canvas
        ref={ref}
        className="toile toile--large toile--tirable"
        role="img"
        aria-label={`Entropie croisée pour y = ${y} et p = ${nombre(q)} : perte ${nombre(perte, 3)}`}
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
        <Curseur libelle="Probabilité prédite $p$" valeur={q} min={0.01} max={0.99} pas={0.01} onChange={setQ} />
      </div>
      <Mesures>
        <Mesure libelle="Perte" valeur={nombre(perte, 3)} ton={perte > 1 ? "alerte" : "ok"} />
        <Mesure libelle="Gradient $\partial L / \partial z = p - y$" valeur={nombre(gradient, 2)} ton="accent" />
      </Mesures>
      <Note texte="Une prédiction sûre d'elle et fausse coûte très cher : la perte tend vers l'infini quand $p \to 0$ alors que $y = 1$. Le gradient par rapport à $z$, lui, reste borné entre $-1$ et $1$ : c'est simplement l'erreur $p - y$." />
    </div>
  );
}
