import { Component, lazy, Suspense, type ReactNode } from "react";
import { useHaloSouris } from "./composants/Effets";
import { choisirSeance, fiches, index } from "./donnees";
import { useSeanceDansAdresse } from "./hooks";
import { PageSeance } from "./PageSeance";

// Le fond 3D (three.js) est chargé à part, après la page : il ne retarde pas l'affichage.
const FondAnime = lazy(() => import("./composants/FondAnime"));

/** Si le fond 3D échoue (WebGL bloqué, vieux navigateur), la page reste intacte. */
class GardeFond extends Component<{ children: ReactNode }, { erreur: boolean }> {
  state = { erreur: false };
  static getDerivedStateFromError() {
    return { erreur: true };
  }
  render() {
    return this.state.erreur ? null : this.props.children;
  }
}

export function App() {
  const [demandee, aller] = useSeanceDansAdresse();
  const id = choisirSeance(demandee);
  const fiche = id ? fiches.get(id) : undefined;
  useHaloSouris();

  return (
    <>
      <div className="fond" aria-hidden="true">
        <GardeFond>
          <Suspense fallback={null}>
            <FondAnime />
          </Suspense>
        </GardeFond>
        <div className="fond__voile" />
      </div>
      {fiche ? (
        // La clé remonte la page à chaque changement de séance : l'état local est alors relu pour la bonne fiche.
        <PageSeance key={fiche.id} fiche={fiche} index={index} onChoisir={aller} />
      ) : (
        <main className="contenu">
          <p className="carte">Aucune fiche de séance n'est encore écrite.</p>
        </main>
      )}
    </>
  );
}
