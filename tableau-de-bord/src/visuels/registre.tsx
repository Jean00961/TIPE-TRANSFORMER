import { Component, lazy, Suspense, useRef, type ComponentType, type LazyExoticComponent, type ReactNode } from "react";
import { EnLigne } from "../texte/Texte";
import catalogue from "./catalogue.json";
import { useVisible } from "./toile";

export interface EntreeCatalogue {
  nom: string;
  titre: string;
  description: string;
}

/** Liste des visuels disponibles : la même que celle lue par verifier_fiches.py. */
export const CATALOGUE: readonly EntreeCatalogue[] = catalogue;

// Chaque visuel est chargé à part, seulement quand il est sur le point d'apparaître à l'écran.
export const COMPOSANTS: Record<string, LazyExoticComponent<ComponentType>> = {
  neurone: lazy(() => import("./widgets/Neurone")),
  perceptron: lazy(() => import("./widgets/Perceptron")),
  xor_3d: lazy(() => import("./widgets/Xor3D")),
  sigmoide: lazy(() => import("./widgets/Sigmoide")),
  entropie: lazy(() => import("./widgets/Entropie")),
  descente: lazy(() => import("./widgets/Descente3D")),
  differences_finies: lazy(() => import("./widgets/DifferencesFinies")),
  mlp: lazy(() => import("./widgets/MlpVivant")),
  init_he: lazy(() => import("./widgets/InitHe")),
  softmax: lazy(() => import("./widgets/Softmax")),
  attention: lazy(() => import("./widgets/Attention")),
  elagage: lazy(() => import("./widgets/Elagage")),
};

export const entreeVisuel = (nom: string): EntreeCatalogue | undefined => CATALOGUE.find((e) => e.nom === nom);

/** Un visuel qui plante n'emporte pas la page : on affiche un message à sa place. */
class Garde extends Component<{ children: ReactNode }, { erreur: boolean }> {
  state = { erreur: false };
  static getDerivedStateFromError() {
    return { erreur: true };
  }
  render() {
    if (this.state.erreur) return <p className="visuel-note">Ce visuel n'a pas pu s'afficher dans ce navigateur.</p>;
    return this.props.children;
  }
}

/** Cadre d'un visuel : titre, description, puis le visuel lui-même, chargé à l'approche. */
export function Visuel({ nom, compact = false }: { nom: string; compact?: boolean }) {
  const entree = entreeVisuel(nom);
  const Composant = COMPOSANTS[nom];
  const cadre = useRef<HTMLElement>(null);
  const proche = useVisible(cadre, "400px");
  const deja = useRef(false);
  if (proche) deja.current = true;
  if (!entree || !Composant) return null;

  return (
    <figure className={`visuel ${compact ? "visuel--compact" : ""}`} ref={cadre} id={`visuel-${nom}`}>
      <figcaption className="visuel__tete">
        <span className="visuel__pastille" aria-hidden="true">
          ◆
        </span>
        <span>
          <span className="visuel__titre">
            <EnLigne texte={entree.titre} />
          </span>
          {!compact && (
            <span className="visuel__description">
              <EnLigne texte={entree.description} />
            </span>
          )}
        </span>
      </figcaption>
      {deja.current ? (
        <Garde>
          <Suspense fallback={<div className="visuel__attente">Chargement du visuel…</div>}>
            <Composant />
          </Suspense>
        </Garde>
      ) : (
        <div className="visuel__attente">Le visuel se charge à l'approche…</div>
      )}
    </figure>
  );
}
