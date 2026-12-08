import { useEffect, useMemo, useState, type ReactNode } from "react";
import { Cloture } from "./composants/Cloture";
import { ListeTexte, QuestionRevelable } from "./composants/communs";
import { Deroule } from "./composants/Deroule";
import { Icone } from "./composants/Icone";
import { Labo, visuelsDeLaFiche } from "./composants/Labo";
import { Lateral, type Categorie } from "./composants/Lateral";
import { PanneauSeance } from "./composants/PanneauSeance";
import { Parcours } from "./composants/Parcours";
import { ReseauAnime } from "./composants/ReseauAnime";
import { Taches } from "./composants/Taches";
import { Theorie } from "./composants/Theorie";
import { useCategorieDansAdresse, useHorloge, useStockageLocal, useTheme } from "./hooks";
import { dateLongue, formaterMinutes, indiceCreneau, minutesDeCode } from "./progression";
import { texteBrut } from "./texte/analyse";
import { Blocs, EnLigne } from "./texte/Texte";
import type { EtatSeance, Fiche, IndexSeances } from "./types";
import { figuresDeLaSeance } from "./visuels/figures";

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
      { id: "accueil", libelle: "Vue d'ensemble", icone: "accueil" },
      { id: "deroule", libelle: "Déroulé", icone: "deroule", badge: "2 h" },
      fiche.rappel_actif.length > 0 && {
        id: "rappel",
        libelle: "Rappel actif",
        icone: "rappel",
        badge: String(fiche.rappel_actif.length),
      },
      { id: "theorie", libelle: "Théorie", icone: "theorie", badge: `${dureeTheorie} min` },
      (visuels.length > 0 || figures.length > 0) && {
        id: "labo",
        libelle: "Labo interactif",
        icone: "labo",
        badge: String(visuels.length + figures.length),
      },
      { id: "code", libelle: "Code", icone: "code", badge: `${code.nombreFaites}/${code.nombreTotal}` },
      { id: "livrables", libelle: "Livrables", icone: "livrables", badge: `${livrablesFaits}/${fiche.livrables.length}` },
      fiche.questions_jury.length > 0 && {
        id: "jury",
        libelle: "Questions de jury",
        icone: "jury",
        badge: String(fiche.questions_jury.length),
      },
      { id: "cloture", libelle: "Clôture et journal", icone: "cloture" },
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

  const contenus: Record<string, () => ReactNode> = {
    accueil: () => (
      <>
        <header className={`heros phase-${fiche.phase}`}>
          <ReseauAnime />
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
          onCocher={(id, fait) => modifier({ coches: { ...etat.coches, [id]: fait } })}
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
        chrono={chrono}
        onDemarrer={demarrer}
        ouvert={menuOuvert}
        onFermer={() => setMenuOuvert(false)}
        onReplier={() => setMenuReplie(true)}
        theme={theme}
        onTheme={basculerTheme}
      />

      <div className="principal">
        <header className="barre-mobile">
          <button
            type="button"
            className="bouton-icone"
            onClick={ouvrirMenu}
            aria-label="Ouvrir le menu"
            title="Ouvrir le menu (Ctrl + B)"
          >
            <Icone nom="menu" />
          </button>
          <span className="barre-mobile__titre">{categorie?.libelle}</span>
          {chrono && <span className="pastille-chrono">{chrono.temps}</span>}
          <button
            type="button"
            className="bouton-icone"
            onClick={basculerTheme}
            aria-label={theme === "sombre" ? "Passer en thème clair" : "Passer en thème sombre"}
            title={theme === "sombre" ? "Thème clair" : "Thème sombre"}
          >
            <Icone nom={theme === "sombre" ? "soleil" : "lune"} />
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

          <div key={active} className="apparition">
            {contenus[active]?.()}
          </div>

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
            Fiche préparée le {dateLongue(fiche.genere_le)}. Les cases cochées et le chrono restent dans ce navigateur.
          </footer>
        </main>
      </div>
    </div>
  );
}
