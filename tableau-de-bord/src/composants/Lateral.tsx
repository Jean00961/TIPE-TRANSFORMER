import { motion } from "motion/react";
import { useState, type MouseEvent } from "react";
import type { IndexSeances } from "../types";
import { Icone, type NomIcone } from "./Icone";

export type GroupeCategorie = "preparer" | "coder" | "conclure";

export interface Categorie {
  id: string;
  libelle: string;
  icone: NomIcone;
  groupe: GroupeCategorie;
  /** Petit compteur affiché à droite du libellé (« 2/5 », « 25 min »). */
  badge?: string;
  /** Vrai quand tout est fait dans la catégorie : le compteur devient une coche verte. */
  complete?: boolean;
}

const GROUPES: { id: GroupeCategorie; titre: string; aide: string }[] = [
  { id: "preparer", titre: "1 · Préparer", aide: "avant de coder : le plan, la théorie, les visuels" },
  { id: "coder", titre: "2 · Coder", aide: "pendant la séance : tâches et livrables" },
  { id: "conclure", titre: "3 · Conclure", aide: "en fin de séance : oral et journal" },
];

/** Anneau de progression (0 à 1). */
function Anneau({ ratio }: { ratio: number }) {
  const r = 15;
  const c = 2 * Math.PI * r;
  const v = Math.min(1, Math.max(0, ratio));
  return (
    <svg className="anneau" viewBox="0 0 40 40" width="44" height="44" aria-hidden="true">
      <circle cx="20" cy="20" r={r} className="anneau__fond" />
      <circle cx="20" cy="20" r={r} className="anneau__valeur" strokeDasharray={c} strokeDashoffset={c * (1 - v)} transform="rotate(-90 20 20)" />
      <text x="20" y="20" className="anneau__texte" textAnchor="middle" dominantBaseline="central">
        {Math.round(v * 100)}%
      </text>
    </svg>
  );
}

/** Le menu de gauche : la séance affichée, ses catégories en trois étapes, puis les 14 séances. */
export function Lateral({
  categories,
  active,
  onCategorie,
  index,
  affichee,
  onSeance,
  seance,
  chrono,
  onDemarrer,
  ouvert,
  onFermer,
  onReplier,
  onRecherche,
}: {
  categories: Categorie[];
  active: string;
  onCategorie: (id: string) => void;
  index: IndexSeances;
  affichee: string;
  onSeance: (id: string) => void;
  seance: { numero: number; titre: string; date: string; progression: number; libelleProgression: string };
  chrono: { temps: string; creneau: string } | null;
  onDemarrer: () => void;
  ouvert: boolean;
  onFermer: () => void;
  /** Sur ordinateur : masque le menu pour laisser toute la largeur au contenu. */
  onReplier: () => void;
  onRecherche: () => void;
}) {
  const phaseAffichee = index.seances.find((s) => s.id === affichee)?.phase;
  const [phasesOuvertes, setPhasesOuvertes] = useState<Record<number, boolean>>(() =>
    phaseAffichee === undefined ? {} : { [phaseAffichee]: true },
  );

  const choisirCategorie = (e: MouseEvent, id: string) => {
    e.preventDefault();
    onCategorie(id);
  };
  const choisirSeance = (e: MouseEvent, id: string) => {
    e.preventDefault();
    onSeance(id);
  };

  return (
    <>
      <div className={`voile ${ouvert ? "voile--visible" : ""}`} onClick={onFermer} aria-hidden="true" />
      <aside className={`lateral ${ouvert ? "lateral--ouvert" : ""}`} aria-label="Menu">
        <div className="lateral__haut">
          <a className="lateral__marque" href="./">
            <span className="lateral__logo" aria-hidden="true">
              <svg viewBox="0 0 32 32" width="20" height="20" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
                <circle cx="7" cy="9" r="2.6" />
                <circle cx="7" cy="23" r="2.6" />
                <circle cx="16" cy="16" r="2.6" />
                <circle cx="25" cy="9" r="2.6" />
                <circle cx="25" cy="23" r="2.6" />
                <path d="M9.3 10.3 13.7 14.7M9.3 21.7l4.4-4.4M18.3 14.7l4.4-4.4M18.3 17.3l4.4 4.4" />
              </svg>
            </span>
            <span className="lateral__nom">
              TIPE Transformer
              <span className="lateral__sous-marque">Fiches de séance</span>
            </span>
          </a>
          <button type="button" className="bouton-icone lateral__fermer" onClick={onFermer} aria-label="Fermer le menu">
            <Icone nom="fermer" />
          </button>
        </div>

        <button type="button" className="recherche-rapide" onClick={onRecherche}>
          <Icone nom="chercher" />
          <span>Aller à…</span>
          <kbd>Ctrl K</kbd>
        </button>

        <section className="carte-seance" aria-label="Séance affichée">
          <div className="carte-seance__haut">
            <Anneau ratio={seance.progression} />
            <div className="carte-seance__texte">
              <span className="carte-seance__num">Séance {seance.numero}</span>
              <span className="carte-seance__titre">{seance.titre}</span>
              <span className="carte-seance__date">{seance.date}</span>
            </div>
          </div>
          <div className="carte-seance__progression">{seance.libelleProgression}</div>
          {chrono ? (
            <div className="carte-seance__chrono" aria-live="polite">
              <span className="carte-seance__temps">{chrono.temps}</span>
              <span className="carte-seance__creneau">{chrono.creneau}</span>
            </div>
          ) : (
            <button type="button" className="bouton bouton--principal bouton--large" onClick={onDemarrer}>
              <Icone nom="lecture" /> Démarrer le chrono
            </button>
          )}
        </section>

        <nav aria-label="Catégories de la fiche" className="lateral__nav">
          {GROUPES.map((g) => {
            const membres = categories.filter((c) => c.groupe === g.id);
            if (membres.length === 0) return null;
            return (
              <div key={g.id} className="lateral__bloc">
                <div className="lateral__groupe" title={g.aide}>
                  {g.titre}
                </div>
                <ul className="lateral__liste">
                  {membres.map((c) => {
                    const estActive = c.id === active;
                    return (
                      <li key={c.id}>
                        <a
                          href={`#${c.id}`}
                          className={`lien-cat ${estActive ? "lien-cat--actif" : ""}`}
                          aria-current={estActive ? "page" : undefined}
                          onClick={(e) => choisirCategorie(e, c.id)}
                        >
                          {estActive && <motion.span layoutId="repere-actif" className="lien-cat__repere" transition={{ type: "spring", stiffness: 500, damping: 38 }} />}
                          <Icone nom={c.icone} />
                          <span className="lien-cat__libelle">{c.libelle}</span>
                          {c.complete ? (
                            <span className="lien-cat__badge lien-cat__badge--ok" title="Tout est fait">
                              ✓
                            </span>
                          ) : (
                            c.badge && <span className="lien-cat__badge">{c.badge}</span>
                          )}
                        </a>
                      </li>
                    );
                  })}
                </ul>
              </div>
            );
          })}
        </nav>

        <nav aria-label="Toutes les séances" className="lateral__seances">
          <div className="lateral__groupe">Toutes les séances</div>
          <div className="legende" aria-label="Légende">
            <span>
              <span className="statut statut--faite phase-1" /> faite
            </span>
            <span>
              <span className="statut statut--prochaine phase-1" /> prochaine
            </span>
            <span>
              <span className="statut" /> à venir
            </span>
            <span>
              <span className="lien-seance__bloq">!</span> bloquante
            </span>
          </div>
          {index.phases.map((phase) => {
            const seances = index.seances.filter((s) => s.phase === phase.numero);
            const faites = seances.filter((s) => s.statut === "faite").length;
            const ouverte = !!phasesOuvertes[phase.numero];
            return (
              <div key={phase.numero} className={`lateral__phase phase-${phase.numero} ${ouverte ? "lateral__phase--ouverte" : ""}`}>
                <button
                  type="button"
                  className="lateral__phase-titre"
                  aria-expanded={ouverte}
                  onClick={() => setPhasesOuvertes((o) => ({ ...o, [phase.numero]: !ouverte }))}
                  title={`Jalon : ${phase.jalon}`}
                >
                  <span className="lateral__phase-nom">
                    Phase {phase.numero} · {phase.titre}
                  </span>
                  <span className="lateral__phase-compte">
                    {faites}/{seances.length}
                  </span>
                  <span className="lateral__chevron" aria-hidden="true">
                    ›
                  </span>
                </button>
                {ouverte && (
                  <motion.ul
                    className="lateral__liste"
                    initial={{ opacity: 0, height: 0 }}
                    animate={{ opacity: 1, height: "auto" }}
                    transition={{ duration: 0.22 }}
                  >
                    {seances.map((s) => {
                      const contenu = (
                        <>
                          <span className={`statut statut--${s.statut}`} aria-hidden="true" />
                          <span className="lien-seance__num">S{s.numero}</span>
                          <span className="lien-seance__titre">{s.titre}</span>
                          {s.bloquante && (
                            <span className="lien-seance__bloq" title="Séance bloquante : son jalon doit être atteint">
                              !
                            </span>
                          )}
                        </>
                      );
                      const bulle = `S${s.numero} : ${s.titre}${s.bloquante ? " (bloquante)" : ""}`;
                      if (!s.fiche) {
                        return (
                          <li key={s.id}>
                            <span className="lien-seance lien-seance--sans-fiche" title={`${bulle} · fiche pas encore écrite`}>
                              {contenu}
                            </span>
                          </li>
                        );
                      }
                      return (
                        <li key={s.id}>
                          <a
                            href={`?s=${s.id}`}
                            className={`lien-seance ${s.id === affichee ? "lien-seance--actif" : ""}`}
                            title={bulle}
                            aria-current={s.id === affichee ? "page" : undefined}
                            onClick={(e) => choisirSeance(e, s.id)}
                          >
                            {contenu}
                          </a>
                        </li>
                      );
                    })}
                  </motion.ul>
                )}
              </div>
            );
          })}
        </nav>

        <div className="lateral__pied">
          <button type="button" className="bouton bouton--discret lateral__replier" onClick={onReplier} title="Replier le menu (Ctrl + B)">
            <Icone nom="replier" /> Replier le menu
          </button>
          <span className="lateral__raccourcis">
            <kbd>←</kbd> <kbd>→</kbd> catégories
          </span>
        </div>
      </aside>
    </>
  );
}
