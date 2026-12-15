import { AnimatePresence, motion } from "motion/react";
import { useEffect, useMemo, useState, type ReactNode } from "react";
import { Cloture } from "./composants/Cloture";
import { ListeTexte, QuestionRevelable } from "./composants/communs";
import { Deroule } from "./composants/Deroule";
import { Confettis, ProgressionLecture, RetourEnHaut } from "./composants/Effets";
import { Icone } from "./composants/Icone";
import { Labo, visuelsDeLaFiche } from "./composants/Labo";
import { Lateral, type Categorie } from "./composants/Lateral";
import { Palette, type Commande } from "./composants/Palette";
import { PanneauSeance } from "./composants/PanneauSeance";
import { Parcours } from "./composants/Parcours";
import { Taches } from "./composants/Taches";
import { Theorie } from "./composants/Theorie";
import { useCategorieDansAdresse, useHorloge, useStockageLocal, useTheme } from "./hooks";
import { dateLongue, formaterMinutes, indiceCreneau, minutesDeCode } from "./progression";
import { texteBrut } from "./texte/analyse";
import { Blocs, EnLigne } from "./texte/Texte";
import type { EtatSeance, Fiche, IndexSeances } from "./types";
import { figuresDeLaSeance } from "./visuels/figures";
import { entreeVisuel } from "./visuels/registre";

const ETAT_VIDE: EtatSeance = { coches: {}, livrables: {} };

/** Accepte l'état stocké s'il a la bonne forme, sinon repart de zéro. */
function normaliserEtat(brut: unknown): EtatSeance {
  if (typeof brut !== "object" || brut === null) return ETAT_VIDE;
  const b = brut as Partial<EtatSeance>;
  return {
    coches: typeof b.coches === "object" && b.coches !== null ? b.coches : {},
    livrables: typeof b.livrables === "object" && b.livrables !== null ? b.livrables : {},
    debut: typeof b.debut === "number" ? b.debut : undefined,
    journal: typeof b.journal === "string" ? b.journal : undefined,
  };
}

/** Sous-titre à l'intérieur d'une catégorie. */
function Bloc({ titre, precision, children }: { titre: string; precision?: string; children: ReactNode }) {
  return (
    <section className="bloc">
      <h2 className="bloc__titre">
        {titre}
        {precision && <span className="discret">{precision}</span>}
      </h2>
      {children}
    </section>
  );
}

export function PageSeance({
  fiche,
  index,
  onChoisir,
}: {
  fiche: Fiche;
  index: IndexSeances;
  onChoisir: (id: string) => void;
}) {
  const [etat, setEtat] = useStockageLocal(`tipe-fiche-${fiche.id}`, ETAT_VIDE, normaliserEtat);
  const [modeRappel, setModeRappel] = useStockageLocal("tipe-mode-rappel", false, (b) => b === true);
  const [menuOuvert, setMenuOuvert] = useState(false);
  // Sur ordinateur, le menu replié reste replié d'une visite à l'autre.
  const [menuReplie, setMenuReplie] = useStockageLocal("tipe-menu-replie", false, (b) => b === true);
  const maintenant = useHorloge(5000);
  const [theme, basculerTheme] = useTheme();
  const [paletteOuverte, setPaletteOuverte] = useState(false);
  const [confettis, setConfettis] = useState(0);
  const visuels = useMemo(() => visuelsDeLaFiche(fiche), [fiche]);
  const figures = useMemo(() => figuresDeLaSeance(fiche.numero), [fiche.numero]);

  const minutesEcoulees = etat.debut === undefined ? null : (maintenant - etat.debut) / 60000;
  const phase = index.phases.find((p) => p.numero === fiche.phase);
  const resume = index.seances.find((s) => s.id === fiche.id);
  const code = minutesDeCode(fiche, etat.coches);
  const dureeTheorie = fiche.theorie.reduce((s, n) => s + n.duree, 0);
  const livrablesFaits = fiche.livrables.filter((_, k) => etat.livrables[k]).length;

  const categories = useMemo(() => {
    const liste: (Categorie | false)[] = [
      { id: "accueil", libelle: "Vue d'ensemble", icone: "accueil", groupe: "preparer" },
      { id: "deroule", libelle: "Déroulé minuté", icone: "deroule", groupe: "preparer", badge: "2 h" },
      fiche.rappel_actif.length > 0 && {
        id: "rappel",
        libelle: "Rappel actif",
        icone: "rappel",
        groupe: "preparer",
        badge: String(fiche.rappel_actif.length),
      },
      { id: "theorie", libelle: "Théorie", icone: "theorie", groupe: "preparer", badge: `${dureeTheorie} min` },
      (visuels.length > 0 || figures.length > 0) && {
        id: "labo",
        libelle: "Labo interactif",
        icone: "labo",
        groupe: "preparer",
        badge: String(visuels.length + figures.length),
      },
      {
        id: "code",
        libelle: "Tâches de code",
        icone: "code",
        groupe: "coder",
        badge: `${code.nombreFaites}/${code.nombreTotal}`,
        complete: code.nombreTotal > 0 && code.nombreFaites === code.nombreTotal,
      },
      {
        id: "livrables",
        libelle: "Livrables",
        icone: "livrables",
        groupe: "coder",
        badge: `${livrablesFaits}/${fiche.livrables.length}`,
        complete: fiche.livrables.length > 0 && livrablesFaits === fiche.livrables.length,
      },
      fiche.questions_jury.length > 0 && {
        id: "jury",
        libelle: "Questions de jury",
        icone: "jury",
        groupe: "conclure",
        badge: String(fiche.questions_jury.length),
      },
      { id: "cloture", libelle: "Clôture et journal", icone: "cloture", groupe: "conclure" },
    ];
    return liste.filter((c): c is Categorie => c !== false);
  }, [fiche, dureeTheorie, code.nombreFaites, code.nombreTotal, livrablesFaits, visuels.length, figures.length]);

  const ids = useMemo(() => categories.map((c) => c.id), [categories]);
  const [active, allerA] = useCategorieDansAdresse(ids);
  const rang = ids.indexOf(active);
  const categorie = categories[rang];
  const precedente = categories[rang - 1];
  const suivante = categories[rang + 1];

  useEffect(() => {
    document.title = `S${fiche.numero} · ${texteBrut(fiche.titre)}`;
  }, [fiche]);

  // Échap ferme le menu sur téléphone.
  useEffect(() => {
    if (!menuOuvert) return;
    const surTouche = (e: KeyboardEvent) => e.key === "Escape" && setMenuOuvert(false);
    window.addEventListener("keydown", surTouche);
    return () => window.removeEventListener("keydown", surTouche);
  }, [menuOuvert]);

  // Ctrl + B (ou Cmd + B) replie ou déplie le menu sur ordinateur.
  useEffect(() => {
    const surTouche = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && !e.altKey && !e.shiftKey && e.key.toLowerCase() === "b") {
        e.preventDefault();
        setMenuReplie((r) => !r);
      }
    };
    window.addEventListener("keydown", surTouche);
    return () => window.removeEventListener("keydown", surTouche);
  }, [setMenuReplie]);

  // Ctrl + K (ou Cmd + K) ouvre la recherche rapide ; ← et → passent d'une catégorie à l'autre.
  useEffect(() => {
    const surTouche = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && !e.altKey && !e.shiftKey && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setPaletteOuverte((o) => !o);
        return;
      }
      if (e.ctrlKey || e.metaKey || e.altKey || e.shiftKey || paletteOuverte) return;
      if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
      // Pas quand on tape du texte, règle un curseur ou fait tourner une scène 3D.
      const cible = e.target as HTMLElement | null;
      if (cible?.closest("input, textarea, select, canvas, [contenteditable='true'], [role='radiogroup']")) return;
      const voisine = e.key === "ArrowLeft" ? precedente : suivante;
      if (voisine) {
        e.preventDefault();
        ouvrirCategorie(voisine.id);
      }
    };
    window.addEventListener("keydown", surTouche);
    return () => window.removeEventListener("keydown", surTouche);
  });

  // Le bouton de la barre du haut ouvre le tiroir sur téléphone, déplie le menu sur ordinateur.
  const ouvrirMenu = () => {
    if (window.matchMedia("(max-width: 900px)").matches) setMenuOuvert(true);
    else setMenuReplie(false);
  };

  const modifier = (changement: Partial<EtatSeance>) => setEtat((e) => ({ ...e, ...changement }));
  const demarrer = () => modifier({ debut: Date.now() });

  const ouvrirCategorie = (id: string) => {
    setMenuOuvert(false);
    allerA(id);
  };

  let chrono: { temps: string; creneau: string } | null = null;
  if (minutesEcoulees !== null) {
    const creneau = fiche.deroule[indiceCreneau(fiche, minutesEcoulees)];
    chrono = { temps: formaterMinutes(minutesEcoulees), creneau: creneau ? texteBrut(creneau.titre) : "Clôture" };
  }

  const commandes: Commande[] = [
    ...categories.map((c) => ({
      id: `cat-${c.id}`,
      libelle: c.libelle,
      groupe: `Séance ${fiche.numero}`,
      icone: c.icone,
      action: () => ouvrirCategorie(c.id),
    })),
    ...visuels.flatMap((nom) => {
      const e = entreeVisuel(nom);
      return e
        ? [
            {
              id: `vis-${nom}`,
              libelle: texteBrut(e.titre),
              groupe: "Visuel du labo",
              icone: "labo" as const,
              motsCles: texteBrut(e.description),
              action: () => {
                ouvrirCategorie("labo");
                window.setTimeout(() => document.getElementById(`visuel-${nom}`)?.scrollIntoView({ behavior: "smooth", block: "start" }), 120);
              },
            },
          ]
        : [];
    }),
    ...index.seances
      .filter((s) => s.fiche && s.id !== fiche.id)
      .map((s) => ({
        id: `seance-${s.id}`,
        libelle: `S${s.numero} · ${s.titre}`,
        groupe: "Autre séance",
        icone: "fleche" as const,
        motsCles: `seance ${s.numero}`,
        action: () => onChoisir(s.id),
      })),
    {
      id: "action-theme",
      libelle: theme === "sombre" ? "Passer en thème clair" : "Passer en thème sombre",
      groupe: "Action",
      icone: theme === "sombre" ? "soleil" : "lune",
      motsCles: "theme couleur sombre clair nuit jour",
      action: basculerTheme,
    },
    ...(etat.debut === undefined
      ? [{ id: "action-chrono", libelle: "Démarrer le chrono de séance", groupe: "Action", icone: "lecture" as const, motsCles: "chrono temps", action: demarrer }]
      : []),
    {
      id: "action-menu",
      libelle: menuReplie ? "Déplier le menu" : "Replier le menu",
      groupe: "Action",
      icone: "replier",
      motsCles: "menu barre laterale",
      action: () => setMenuReplie((r) => !r),
    },
  ];

  const contenus: Record<string, () => ReactNode> = {
    accueil: () => (
      <>
        <header className={`heros phase-${fiche.phase}`}>
          <div className="heros__texte">
            <div className="heros__surtitre">
              Séance {fiche.numero} / {index.seances.length}
              {phase && (
                <>
                  {" "}
                  · Phase {phase.numero} : {phase.titre}
                </>
              )}
            </div>
            <h1 className="heros__titre">
              <EnLigne texte={fiche.titre} />
            </h1>
            <p className="heros__objectif">
              <EnLigne texte={fiche.objectif} />
            </p>
            <div className="entete__meta">
              <span className="puce puce--date">{dateLongue(fiche.date)}</span>
              <span className="puce">
                Pilote <b>{fiche.pilote}</b>
              </span>
              <span className="puce">
                Copilote <b>{fiche.copilote}</b>
              </span>
              {resume?.bloquante && <span className="badge badge--alerte">séance bloquante</span>}
            </div>
            {phase && (
              <p className="heros__jalon">
                Jalon de fin de phase : <EnLigne texte={phase.jalon} />
              </p>
            )}
            {visuels.length > 0 && (
              <button type="button" className="bouton bouton--lumineux" onClick={() => ouvrirCategorie("labo")}>
                <Icone nom="labo" /> Ouvrir le labo : {visuels.length} visuel{visuels.length > 1 ? "s" : ""} à manipuler
              </button>
            )}
          </div>
        </header>

        <Parcours index={index} affichee={fiche.id} onSeance={onChoisir} />

        <PanneauSeance
          fiche={fiche}
          coches={etat.coches}
          minutesEcoulees={minutesEcoulees}
          onDemarrer={demarrer}
          onRemettreAZero={() => modifier({ debut: undefined })}
        />

        <Bloc titre="Où on en est">
          <div className="carte">
            <Blocs texte={fiche.etat.resume} />
            {fiche.etat.reliquats.length > 0 && (
              <>
                <p className="sous-titre">Reliquats de la séance précédente, à faire en premier</p>
                <ListeTexte items={fiche.etat.reliquats} />
              </>
            )}
          </div>
          {fiche.etat.alertes.map((a, k) => (
            <div key={k} className="alerte">
              <strong>À surveiller · </strong>
              <EnLigne texte={a} />
            </div>
          ))}
        </Bloc>

        <Bloc titre="À la fin de la séance, on sait…">
          <div className="carte">
            <ListeTexte items={fiche.acquis} className="acquis" />
          </div>
        </Bloc>
      </>
    ),

    deroule: () => <Deroule fiche={fiche} minutesEcoulees={minutesEcoulees} />,

    rappel: () => (
      <>
        <p className="intro">De tête, sans notes : on répond à voix haute, puis on vérifie.</p>
        <div className="pile">
          {fiche.rappel_actif.map((q, k) => (
            <div key={k} className="carte">
              <QuestionRevelable question={q.question} reponse={q.reponse} libelle="Voir la réponse" />
            </div>
          ))}
        </div>
      </>
    ),

    theorie: () => (
      <>
        <label className="interrupteur intro" title="Masque la théorie pour se tester avant de la relire">
          <input type="checkbox" checked={modeRappel} onChange={(e) => setModeRappel(e.target.checked)} />
          Mode rappel : masquer les notions pour se tester avant de les relire
        </label>
        <Theorie notions={fiche.theorie} modeRappel={modeRappel} />
      </>
    ),

    labo: () => <Labo fiche={fiche} figures={figures} />,

    code: () => (
      <>
        <p className="intro">
          {code.total} min hors bonus · {code.nombreFaites} / {code.nombreTotal} tâches faites. Une tâche cochée se replie.
        </p>
        <Taches
          taches={fiche.taches}
          coches={etat.coches}
          onCocher={(id, fait) => {
            const coches = { ...etat.coches, [id]: fait };
            const apres = minutesDeCode(fiche, coches);
            if (fait && apres.nombreTotal > 0 && apres.nombreFaites === apres.nombreTotal && code.nombreFaites < code.nombreTotal) {
              setConfettis((c) => c + 1);
            }
            modifier({ coches });
          }}
        />
        {fiche.plan_b.length > 0 && (
          <Bloc titre="Si on prend du retard">
            <div className="carte">
              <ListeTexte items={fiche.plan_b} />
            </div>
          </Bloc>
        )}
      </>
    ),

    livrables: () => (
      <div className="carte">
        <ul className="cases">
          {fiche.livrables.map((l, k) => (
            <li key={k}>
              <label>
                <input
                  type="checkbox"
                  checked={!!etat.livrables[k]}
                  onChange={(e) => modifier({ livrables: { ...etat.livrables, [k]: e.target.checked } })}
                />
                <span>
                  <EnLigne texte={l} />
                </span>
              </label>
            </li>
          ))}
        </ul>
      </div>
    ),

    jury: () => (
      <div className="pile">
        {fiche.questions_jury.map((q, k) => (
          <div key={k} className="carte">
            <QuestionRevelable question={q.question} reponse={q.piste} libelle="Voir une piste de réponse" />
          </div>
        ))}
      </div>
    ),

    cloture: () => (
      <Cloture fiche={fiche} coches={etat.coches} journal={etat.journal} onJournal={(journal) => modifier({ journal })} />
    ),
  };

  return (
    <div className={`appli ${menuReplie ? "appli--reduit" : ""}`}>
      <Lateral
        categories={categories}
        active={active}
        onCategorie={ouvrirCategorie}
        index={index}
        affichee={fiche.id}
        onSeance={(id) => {
          setMenuOuvert(false);
          onChoisir(id);
        }}
        seance={{
          numero: fiche.numero,
          titre: texteBrut(fiche.titre),
          date: dateLongue(fiche.date),
          progression: code.total ? code.faites / code.total : 0,
          libelleProgression: `${code.nombreFaites} / ${code.nombreTotal} tâches de code faites`,
        }}
        chrono={chrono}
        onDemarrer={demarrer}
        ouvert={menuOuvert}
        onFermer={() => setMenuOuvert(false)}
        onReplier={() => setMenuReplie(true)}
        onRecherche={() => {
          setMenuOuvert(false);
          setPaletteOuverte(true);
        }}
      />

      <div className="principal">
        <header className="barre-haut">
          <ProgressionLecture />
          <button
            type="button"
            className="bouton-icone barre-haut__menu"
            onClick={ouvrirMenu}
            aria-label="Ouvrir le menu"
            title="Ouvrir le menu (Ctrl + B)"
          >
            <Icone nom="menu" />
          </button>
          <nav className="fil-ariane" aria-label="Vous êtes ici">
            <span className="fil-ariane__seance">S{fiche.numero}</span>
            <span className="fil-ariane__sep" aria-hidden="true">
              /
            </span>
            <span className="fil-ariane__cat">{categorie?.libelle}</span>
            {rang >= 0 && (
              <span className="fil-ariane__rang">
                {rang + 1} / {categories.length}
              </span>
            )}
          </nav>
          <button type="button" className="barre-haut__recherche" onClick={() => setPaletteOuverte(true)} aria-label="Recherche rapide (Ctrl + K)">
            <Icone nom="chercher" />
            <span>Rechercher</span>
            <kbd>Ctrl K</kbd>
          </button>
          {chrono && (
            <span className="pastille-chrono" title={chrono.creneau}>
              {chrono.temps}
            </span>
          )}
          <button
            type="button"
            className="bouton-theme"
            data-theme={theme}
            onClick={basculerTheme}
            aria-label={theme === "sombre" ? "Passer en thème clair" : "Passer en thème sombre"}
            title={theme === "sombre" ? "Thème clair" : "Thème sombre"}
          >
            <span className="bouton-theme__piste" aria-hidden="true" />
            <span className="bouton-theme__curseur" aria-hidden="true" />
            <span className="bouton-theme__icone bouton-theme__soleil" aria-hidden="true">
              <Icone nom="soleil" />
            </span>
            <span className="bouton-theme__icone bouton-theme__lune" aria-hidden="true">
              <Icone nom="lune" />
            </span>
          </button>
        </header>

        <main className="contenu">
          {active !== "accueil" && (
            <>
              <div className="contenu__surtitre">
                Séance {fiche.numero} / {index.seances.length} · <EnLigne texte={fiche.titre} />
              </div>
              <h1 className="contenu__titre">
                {categorie && <Icone nom={categorie.icone} />}
                {categorie?.libelle}
              </h1>
            </>
          )}

          <AnimatePresence mode="wait" initial={false}>
            <motion.div
              key={active}
              className="apparition"
              initial={{ opacity: 0, y: 14, filter: "blur(4px)" }}
              animate={{ opacity: 1, y: 0, filter: "blur(0px)" }}
              exit={{ opacity: 0, y: -8, filter: "blur(2px)" }}
              transition={{ duration: 0.28, ease: [0.22, 1, 0.36, 1] }}
            >
              {contenus[active]?.()}
            </motion.div>
          </AnimatePresence>

          <nav className="pagination" aria-label="Catégorie précédente ou suivante">
            {precedente ? (
              <a
                href={`#${precedente.id}`}
                className="pagination__lien"
                onClick={(e) => {
                  e.preventDefault();
                  ouvrirCategorie(precedente.id);
                }}
              >
                <span className="discret">Précédent</span>
                <span>← {precedente.libelle}</span>
              </a>
            ) : (
              <span />
            )}
            {suivante && (
              <a
                href={`#${suivante.id}`}
                className="pagination__lien pagination__lien--suivant"
                onClick={(e) => {
                  e.preventDefault();
                  ouvrirCategorie(suivante.id);
                }}
              >
                <span className="discret">Suivant</span>
                <span>{suivante.libelle} →</span>
              </a>
            )}
          </nav>

          <footer className="pied discret">
            Fiche préparée le {dateLongue(fiche.genere_le)}. Les cases cochées et le chrono restent dans ce navigateur. Raccourcis :{" "}
            <kbd>Ctrl K</kbd> recherche, <kbd>←</kbd> <kbd>→</kbd> catégories, <kbd>Ctrl B</kbd> menu.
          </footer>
        </main>
      </div>

      <Palette ouverte={paletteOuverte} onFermer={() => setPaletteOuverte(false)} commandes={commandes} />
      <RetourEnHaut />
      <Confettis declencheur={confettis} />
    </div>
  );
}
