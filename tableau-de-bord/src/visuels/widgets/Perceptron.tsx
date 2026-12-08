import { useEffect, useMemo, useRef, useState } from "react";
import { Choix, Commandes, Curseur, Mesure, Mesures, Note, nombre } from "../commandes";
import { alpha, couleurProba, usePalette } from "../couleurs";
import { bienClasses, borneNovikoff, echelon, etapePerceptron, nuageSeparable, porteLogique, type Droite, type JeuDonnees } from "../modeles";
import { creerRepere, dessinerAxes, dessinerPoints, peindreChamp, tracerDroite } from "../plan2d";
import { useBoucle, useToile } from "../toile";

type NomJeu = "ET" | "OU" | "XOR" | "nuage";

const EPOQUES_MAX = 40;

interface Etat {
  droite: Droite;
  /** Exemple qui sera traité au prochain pas. */
  indice: number;
  epoque: number;
  corrections: number;
  correctionsEpoque: number;
  fini: "" | "converge" | "abandon";
  traces: Droite[];
}

const DEPART: Etat = {
  droite: { w: [0, 0], b: 0 },
  indice: 0,
  epoque: 1,
  corrections: 0,
  correctionsEpoque: 0,
  fini: "",
  traces: [],
};

function avancer(e: Etat, jeu: JeuDonnees, eta: number): Etat {
  if (e.fini) return e;
  const x = jeu.x[e.indice];
  const y = jeu.y[e.indice];
  if (!x || y === undefined) return e;
  const { droite, correction } = etapePerceptron(e.droite, x, y, eta);
  const suivant: Etat = {
    ...e,
    droite,
    corrections: e.corrections + (correction ? 1 : 0),
    correctionsEpoque: e.correctionsEpoque + (correction ? 1 : 0),
    traces: correction ? [...e.traces, e.droite].slice(-10) : e.traces,
    indice: e.indice + 1,
  };
  if (suivant.indice >= jeu.x.length) {
    // Fin d'une époque : convergé si aucune correction pendant tout le passage.
    if (suivant.correctionsEpoque === 0) return { ...suivant, indice: 0, fini: "converge" };
    if (suivant.epoque >= EPOQUES_MAX) return { ...suivant, indice: 0, fini: "abandon" };
    return { ...suivant, indice: 0, epoque: suivant.epoque + 1, correctionsEpoque: 0 };
  }
  return suivant;
}

export default function Perceptron() {
  const p = usePalette();
  const [nom, setNom] = useState<NomJeu>("nuage");
  const [graine, setGraine] = useState(3);
  const [eta, setEta] = useState(1);
  const [vitesse, setVitesse] = useState(8);
  const [lecture, setLecture] = useState(false);
  const [etat, setEtat] = useState<Etat>(DEPART);
  const accumulateur = useRef(0);

  const { jeu, separatrice } = useMemo(() => {
    if (nom === "nuage") {
      const n = nuageSeparable(36, 0.12, graine);
      return { jeu: n as JeuDonnees, separatrice: n.separatrice };
    }
    const sep: Record<string, [number, number, number] | null> = { ET: [1, 1, -1.5], OU: [1, 1, -0.5], XOR: null };
    return { jeu: porteLogique(nom), separatrice: sep[nom] ?? null };
  }, [nom, graine]);

  useEffect(() => {
    if (etat.fini) setLecture(false);
  }, [etat.fini]);

  const novikoff = separatrice ? borneNovikoff(jeu, separatrice) : null;

  const recommencer = () => {
    setEtat(DEPART);
    setLecture(false);
    accumulateur.current = 0;
  };

  useBoucle(lecture, (dt) => {
    accumulateur.current += dt * vitesse;
    if (accumulateur.current < 1) return;
    const n = Math.floor(accumulateur.current);
    accumulateur.current -= n;
    setEtat((e) => {
      let s = e;
      for (let k = 0; k < n; k++) s = avancer(s, jeu, eta);
      return s;
    });
  });

  const bornes = nom === "nuage" ? { xmin: -1.15, xmax: 1.15, ymin: -1.15, ymax: 1.15 } : { xmin: -0.6, xmax: 1.6, ymin: -0.6, ymax: 1.6 };
  const d = etat.droite;
  const droiteVisible = Math.abs(d.w[0]) + Math.abs(d.w[1]) > 1e-9;

  const { ref } = useToile((ctx, l, h) => {
    const r = creerRepere(l, h, bornes, [12, 12, 26, 34], true);
    peindreChamp(ctx, r, (x, y) => couleurProba(p, droiteVisible ? echelon(d.w[0] * x + d.w[1] * y + d.b) : 0.5, 0.5));
    dessinerAxes(ctx, r, p, { libelleX: "x₁", libelleY: "x₂", quadrillage: false });
    etat.traces.forEach((t, k) => {
      if (Math.abs(t.w[0]) + Math.abs(t.w[1]) > 1e-9) {
        tracerDroite(ctx, r, t.w[0], t.w[1], t.b, alpha(p.texteDoux, 0.08 + (0.3 * (k + 1)) / etat.traces.length), 1.5, [5, 4]);
      }
    });
    if (droiteVisible) tracerDroite(ctx, r, d.w[0], d.w[1], d.b, p.texte, 2.8);
    const erreurs = jeu.x.map((x, i) => droiteVisible && echelon(d.w[0] * x[0] + d.w[1] * x[1] + d.b) !== jeu.y[i]);
    dessinerPoints(ctx, r, p, jeu.x, jeu.y, {
      rayon: nom === "nuage" ? 6 : 9,
      erreurs,
      surligne: etat.fini ? undefined : etat.indice,
    });
  });

  const justes = bienClasses(d, jeu);
  const etatTexte =
    etat.fini === "converge"
      ? `Convergé en ${etat.epoque} époque${etat.epoque > 1 ? "s" : ""}`
      : etat.fini === "abandon"
        ? `Toujours des erreurs après ${EPOQUES_MAX} époques`
        : lecture
          ? "Apprentissage…"
          : etat.corrections === 0 && etat.indice === 0
            ? "Prêt"
            : "En pause";

  return (
    <div className="visuel-corps">
      <Commandes>
        <Choix
          libelle="Données"
          valeur={nom}
          onChange={(v) => {
            setNom(v);
            recommencer();
          }}
          options={[
            { valeur: "nuage", libelle: "Nuage séparable" },
            { valeur: "ET", libelle: "ET" },
            { valeur: "OU", libelle: "OU" },
            { valeur: "XOR", libelle: "XOR" },
          ]}
        />
      </Commandes>
      <canvas
        ref={ref}
        className="toile toile--carree"
        role="img"
        aria-label={`Perceptron sur ${nom} : ${justes} points bien classés sur ${jeu.x.length}`}
      />
      <div className="boutons boutons--visuel">
        <button
          type="button"
          className="bouton bouton--principal"
          onClick={() => {
            if (etat.fini) {
              recommencer();
              setLecture(true);
            } else {
              setLecture((l) => !l);
            }
          }}
        >
          {lecture ? "Pause" : etat.fini ? "Recommencer" : "Lancer"}
        </button>
        <button type="button" className="bouton" disabled={lecture || !!etat.fini} onClick={() => setEtat((e) => avancer(e, jeu, eta))}>
          Un pas
        </button>
        <button type="button" className="bouton" onClick={recommencer}>
          Remettre w = 0
        </button>
        {nom === "nuage" && (
          <button
            type="button"
            className="bouton"
            onClick={() => {
              setGraine((g) => g + 1);
              recommencer();
            }}
          >
            Nouveau nuage
          </button>
        )}
      </div>
      <div className="curseurs">
        <Curseur libelle="Pas $\eta$" valeur={eta} min={0.05} max={2} pas={0.05} onChange={setEta} />
        <Curseur libelle="Vitesse" valeur={vitesse} min={1} max={40} pas={1} onChange={setVitesse} format={(v) => `${v} pas/s`} />
      </div>
      <Mesures>
        <Mesure libelle="État" valeur={etatTexte} ton={etat.fini === "converge" ? "ok" : etat.fini === "abandon" ? "alerte" : undefined} />
        <Mesure libelle="Époque" valeur={String(etat.epoque)} />
        <Mesure libelle="Corrections" valeur={String(etat.corrections)} ton="accent" />
        <Mesure
          libelle="Borne $(R/\gamma)^2$"
          valeur={novikoff ? (novikoff.borne < 1e5 ? nombre(novikoff.borne, 0) : "très grande") : "aucune (pas séparable)"}
        />
      </Mesures>
      <Note texte="Partant de $w = 0$, changez $\eta$ et relancez sur le nuage : la suite des corrections ne change pas, seule l'échelle de $w$ change. Sur ET et OU, des points tombent pile sur la droite ($z = 0$) et les arrondis des flottants ($0{,}1 + 0{,}2 
eq 0{,}3$) peuvent faire basculer ce cas d'égalité. La borne de Novikoff est calculée avec la marge de la droite qui a servi à étiqueter les points." />
    </div>
  );
}
