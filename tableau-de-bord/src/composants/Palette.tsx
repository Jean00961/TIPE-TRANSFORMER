import { AnimatePresence, motion } from "motion/react";
import { useEffect, useMemo, useRef, useState } from "react";
import { Icone, type NomIcone } from "./Icone";

export interface Commande {
  id: string;
  libelle: string;
  groupe: string;
  icone: NomIcone;
  /** Mots en plus pour la recherche (titre complet, numéro…). */
  motsCles?: string;
  action: () => void;
}

/** Minuscules sans accents, pour chercher « theorie » et trouver « Théorie ». */
export const normaliser = (t: string): string =>
  t
    .normalize("NFD")
    .replace(/[̀-ͯ]/g, "")
    .toLowerCase();

/** Garde les commandes dont le texte contient tous les mots tapés. */
export function filtrerCommandes(commandes: Commande[], requete: string): Commande[] {
  const mots = normaliser(requete).split(/\s+/).filter(Boolean);
  if (mots.length === 0) return commandes;
  return commandes.filter((c) => {
    const texte = normaliser(`${c.libelle} ${c.groupe} ${c.motsCles ?? ""}`);
    return mots.every((m) => texte.includes(m));
  });
}

/** Recherche rapide (Ctrl + K) : catégories, séances, visuels et actions, au clavier. */
export function Palette({ ouverte, onFermer, commandes }: { ouverte: boolean; onFermer: () => void; commandes: Commande[] }) {
  const [requete, setRequete] = useState("");
  const [rang, setRang] = useState(0);
  const saisie = useRef<HTMLInputElement>(null);
  const liste = useRef<HTMLUListElement>(null);
  const resultats = useMemo(() => filtrerCommandes(commandes, requete), [commandes, requete]);

  useEffect(() => {
    if (ouverte) {
      setRequete("");
      setRang(0);
      // Laisse le temps à la fenêtre d'apparaître avant de donner le focus.
      window.setTimeout(() => saisie.current?.focus(), 20);
    }
  }, [ouverte]);

  useEffect(() => setRang(0), [requete]);

  useEffect(() => {
    liste.current?.querySelector<HTMLElement>(`[data-rang="${rang}"]`)?.scrollIntoView({ block: "nearest" });
  }, [rang]);

  const executer = (c: Commande | undefined) => {
    if (!c) return;
    onFermer();
    c.action();
  };

  return (
    <AnimatePresence>
      {ouverte && (
        <motion.div
          className="palette__voile"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.15 }}
          onMouseDown={(e) => e.target === e.currentTarget && onFermer()}
        >
          <motion.div
            className="palette"
            role="dialog"
            aria-modal="true"
            aria-label="Recherche rapide"
            initial={{ opacity: 0, y: -16, scale: 0.97 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: -10, scale: 0.98 }}
            transition={{ type: "spring", stiffness: 420, damping: 32 }}
          >
            <div className="palette__champ">
              <Icone nom="chercher" />
              <input
                ref={saisie}
                value={requete}
                onChange={(e) => setRequete(e.target.value)}
                placeholder="Catégorie, séance, visuel, action…"
                aria-label="Rechercher"
                aria-controls="palette-resultats"
                aria-activedescendant={resultats[rang] ? `palette-${resultats[rang].id}` : undefined}
                onKeyDown={(e) => {
                  if (e.key === "ArrowDown") {
                    e.preventDefault();
                    setRang((r) => Math.min(resultats.length - 1, r + 1));
                  } else if (e.key === "ArrowUp") {
                    e.preventDefault();
                    setRang((r) => Math.max(0, r - 1));
                  } else if (e.key === "Enter") {
                    e.preventDefault();
                    executer(resultats[rang]);
                  } else if (e.key === "Escape") {
                    e.preventDefault();
                    onFermer();
                  }
                }}
              />
              <kbd>Échap</kbd>
            </div>
            <ul className="palette__resultats" id="palette-resultats" role="listbox" ref={liste}>
              {resultats.length === 0 && <li className="palette__vide">Aucun résultat pour « {requete} ».</li>}
              {resultats.map((c, k) => (
                <li
                  key={c.id}
                  id={`palette-${c.id}`}
                  role="option"
                  aria-selected={k === rang}
                  data-rang={k}
                  className={`palette__item ${k === rang ? "palette__item--actif" : ""}`}
                  onMouseMove={() => setRang(k)}
                  onClick={() => executer(c)}
                >
                  <Icone nom={c.icone} />
                  <span className="palette__libelle">{c.libelle}</span>
                  <span className="palette__groupe">{c.groupe}</span>
                </li>
              ))}
            </ul>
            <div className="palette__pied">
              <span>
                <kbd>↑</kbd> <kbd>↓</kbd> choisir
              </span>
              <span>
                <kbd>Entrée</kbd> ouvrir
              </span>
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
