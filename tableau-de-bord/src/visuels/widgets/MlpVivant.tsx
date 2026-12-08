import { useMemo, useRef, useState } from "react";
import { Choix, Commandes, Curseur, Mesure, Mesures, Note, nombre } from "../commandes";
import { alpha, couleurProbaNiveaux, usePalette } from "../couleurs";
import { coutMlp, creerMlp, jeu2D, pasMlp, precision, predire, type Activation, type Mlp, type NomJeu2D } from "../modeles";
import { creerRepere, dessinerPoints, peindreChamp, tracerNiveau } from "../plan2d";
import { useBoucle, useToile, useVisible } from "../toile";

type Architecture = "4" | "8" | "8-8" | "16-16";

const couchesCachees = (a: Architecture) => a.split("-").map(Number);

/** Un petit MLP entraîné en direct dans le navigateur : frontière, coût et poids. */
export default function MlpVivant() {
  const p = usePalette();
  const [donnees, setDonnees] = useState<NomJeu2D>("cercles");
  const [archi, setArchi] = useState<Architecture>("8-8");
  const [activation, setActivation] = useState<Activation>("tanh");
  const [eta, setEta] = useState(0.5);
  const [vitesse, setVitesse] = useState(10);
  const [lecture, setLecture] = useState(true);
  const [graine, setGraine] = useState(1);
  const [, setImage] = useState(0);

  const jeu = useMemo(() => jeu2D(donnees, donnees === "spirale" ? 240 : 180, 5), [donnees]);
  const reseau = useRef<Mlp>(creerMlp([2, ...couchesCachees(archi), 1], activation, graine));
  const historique = useRef<number[]>([]);
  const iterations = useRef(0);
  const conteneur = useRef<HTMLDivElement>(null);
  const visible = useVisible(conteneur);

  // Nouveau réseau quand on change d'architecture, d'activation, de données ou de graine.
  const cle = `${archi}|${activation}|${donnees}|${graine}`;
  const cleCourante = useRef(cle);
  if (cleCourante.current !== cle) {
    cleCourante.current = cle;
    reseau.current = creerMlp([2, ...couchesCachees(archi), 1], activation, graine);
    historique.current = [];
    iterations.current = 0;
  }

  useBoucle(lecture && visible, () => {
    for (let k = 0; k < vitesse; k++) pasMlp(reseau.current, jeu, eta);
    iterations.current += vitesse;
    const c = coutMlp(reseau.current, jeu);
    historique.current.push(c);
    if (historique.current.length > 600) historique.current.splice(0, historique.current.length - 600);
    setImage((i) => i + 1);
  });

  const m = reseau.current;
  const cout = historique.current.at(-1) ?? coutMlp(m, jeu);
  const acc = precision(m, jeu);

  const plan = useToile((ctx, l, h) => {
    const r = creerRepere(l, h, { xmin: -1.25, xmax: 1.25, ymin: -1.25, ymax: 1.25 }, [6, 6, 6, 6], true);
    peindreChamp(ctx, r, (x, y) => couleurProbaNiveaux(p, predire(m, [x, y])), 4);
    // La frontière de décision p = 0,5, en trait fin.
    tracerNiveau(ctx, r, (x, y) => predire(m, [x, y]), 0.5, alpha(p.texte, 0.85), 2, 70);
    dessinerPoints(ctx, r, p, jeu.x, jeu.y, { rayon: 4.2 });
  });

  const cote = useToile((ctx, l, h) => {
    // En haut : le graphe du réseau. En bas : la courbe de coût.
    const hg = h * 0.6;
    const tailles = m.tailles;
    const x = (c: number) => 24 + ((l - 48) * c) / (tailles.length - 1);
    const y = (c: number, i: number) => {
      const n = tailles[c] ?? 1;
      const pas = Math.min(18, (hg - 24) / Math.max(1, n - 1));
      return hg / 2 + (i - (n - 1) / 2) * pas;
    };
    let wmax = 1e-6;
    for (const Wl of m.W) for (const ligne of Wl) for (const v of ligne) wmax = Math.max(wmax, Math.abs(v));
    m.W.forEach((Wl, c) =>
      Wl.forEach((ligne, i) =>
        ligne.forEach((v, j) => {
          ctx.strokeStyle = alpha(v >= 0 ? p.classe1 : p.classe0, 0.25 + 0.6 * Math.min(1, Math.abs(v) / wmax));
          ctx.lineWidth = 0.4 + 3 * (Math.abs(v) / wmax);
          ctx.beginPath();
          ctx.moveTo(x(c), y(c, i));
          ctx.lineTo(x(c + 1), y(c + 1, j));
          ctx.stroke();
        }),
      ),
    );
    tailles.forEach((n, c) => {
      for (let i = 0; i < n; i++) {
        ctx.beginPath();
        ctx.arc(x(c), y(c, i), 4.5, 0, 2 * Math.PI);
        ctx.fillStyle = p.surface;
        ctx.fill();
        ctx.lineWidth = 1.5;
        ctx.strokeStyle = p.texteDoux;
        ctx.stroke();
      }
    });

    const histo = historique.current;
    const haut = hg + 18;
    const bas = h - 8;
    ctx.fillStyle = p.texteDoux;
    ctx.font = "11px Inter, system-ui, sans-serif";
    ctx.fillText("coût (échelle log)", 8, haut - 4);
    ctx.strokeStyle = alpha(p.texteDoux, 0.25);
    ctx.strokeRect(8, haut, l - 16, bas - haut);
    if (histo.length > 1) {
      const logs = histo.map((v) => Math.log10(Math.max(v, 1e-4)));
      const mini = Math.min(...logs, -2);
      const maxi = Math.max(...logs);
      ctx.strokeStyle = p.accent;
      ctx.lineWidth = 2;
      ctx.beginPath();
      logs.forEach((v, k) => {
        const X = 8 + ((l - 16) * k) / (logs.length - 1);
        const Y = bas - ((bas - haut) * (v - mini)) / (maxi - mini || 1);
        if (k === 0) ctx.moveTo(X, Y);
        else ctx.lineTo(X, Y);
      });
      ctx.stroke();
    }
  });

  return (
    <div className="visuel-corps" ref={conteneur}>
      <Commandes>
        <Choix
          libelle="Données"
          valeur={donnees}
          onChange={setDonnees}
          options={[
            { valeur: "xor", libelle: "XOR" },
            { valeur: "cercles", libelle: "Cercles" },
            { valeur: "lunes", libelle: "Lunes" },
            { valeur: "spirale", libelle: "Spirale" },
          ]}
        />
        <Choix
          libelle="Couches cachées"
          valeur={archi}
          onChange={setArchi}
          options={[
            { valeur: "4", libelle: "2-4-1" },
            { valeur: "8", libelle: "2-8-1" },
            { valeur: "8-8", libelle: "2-8-8-1" },
            { valeur: "16-16", libelle: "2-16-16-1" },
          ]}
        />
        <Choix
          libelle="Activation"
          valeur={activation}
          onChange={setActivation}
          options={[
            { valeur: "tanh", libelle: "tanh" },
            { valeur: "relu", libelle: "ReLU" },
          ]}
        />
      </Commandes>
      <div className="toiles-cote toiles-cote--mlp">
        <canvas ref={plan.ref} className="toile toile--carree" role="img" aria-label={`Frontière apprise sur ${donnees} : précision ${Math.round(acc * 100)} %`} />
        <canvas ref={cote.ref} className="toile toile--reseau" role="img" aria-label="Graphe du réseau (épaisseur proportionnelle au poids) et courbe de coût" />
      </div>
      <div className="boutons boutons--visuel">
        <button type="button" className="bouton bouton--principal" onClick={() => setLecture((l) => !l)}>
          {lecture ? "Pause" : "Reprendre"}
        </button>
        <button type="button" className="bouton" onClick={() => setGraine((g) => g + 1)}>
          Nouveaux poids
        </button>
      </div>
      <div className="curseurs">
        <Curseur libelle="Pas $\eta$" valeur={eta} min={0.02} max={2} pas={0.02} onChange={setEta} />
        <Curseur libelle="Itérations par image" valeur={vitesse} min={1} max={40} pas={1} onChange={setVitesse} format={(v) => String(v)} />
      </div>
      <Mesures>
        <Mesure libelle="Itérations" valeur={String(iterations.current)} />
        <Mesure libelle="Coût" valeur={nombre(cout, 4)} ton="accent" />
        <Mesure libelle="Précision" valeur={`${Math.round(acc * 100)} %`} ton={acc >= 0.95 ? "ok" : undefined} />
      </Mesures>
      <Note texte="Fond : la probabilité prédite $p$ (classe orange) par tranches de 0,1, et le trait marque la frontière $p = 0{,}5$. Graphe : orange pour un poids positif, bleu pour un négatif ; l'épaisseur suit $|w|$. La rétropropagation de cette animation est écrite en JavaScript pour le site : ce n'est pas votre code NumPy. Essayez la spirale avec 2-4-1 puis 2-16-16-1, ou ReLU avec un grand $\eta$." />
    </div>
  );
}
