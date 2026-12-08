import { useEffect, useState } from "react";
import { EnLigne } from "../texte/Texte";
import type { Fiche } from "../types";
import type { Figure } from "../visuels/figures";
import { Visuel } from "../visuels/registre";

/** Noms des visuels rattachés aux notions de la fiche, sans doublon, dans l'ordre de la théorie. */
export const visuelsDeLaFiche = (fiche: Fiche): string[] => [...new Set(fiche.theorie.flatMap((n) => (n.visuel ? [n.visuel] : [])))];

/** La catégorie « Labo » : tous les visuels de la séance, puis les figures du dépôt. */
export function Labo({ fiche, figures }: { fiche: Fiche; figures: Figure[] }) {
  const visuels = visuelsDeLaFiche(fiche);
  const [agrandie, setAgrandie] = useState<Figure | null>(null);

  useEffect(() => {
    if (!agrandie) return;
    const surTouche = (e: KeyboardEvent) => e.key === "Escape" && setAgrandie(null);
    window.addEventListener("keydown", surTouche);
    return () => window.removeEventListener("keydown", surTouche);
  }, [agrandie]);

  return (
    <>
      {visuels.length > 0 && (
        <>
          <p className="intro">On manipule avant de coder : chaque visuel illustre une notion de la théorie. Tout est calculé en direct dans le navigateur.</p>
          <div className="pile pile--visuels">
            {visuels.map((nom) => {
              const notion = fiche.theorie.find((n) => n.visuel === nom);
              return (
                <div key={nom}>
                  {notion && (
                    <div className="labo__notion">
                      Notion : <EnLigne texte={notion.titre} />
                    </div>
                  )}
                  <Visuel nom={nom} />
                </div>
              );
            })}
          </div>
        </>
      )}

      {figures.length > 0 && (
        <section className="bloc">
          <h2 className="bloc__titre">
            Nos figures <span className="discret">dossier S{fiche.numero}/figures du dépôt</span>
          </h2>
          <div className="galerie">
            {figures.map((f) => (
              <button key={f.url} type="button" className="galerie__figure" onClick={() => setAgrandie(f)} aria-label={`Agrandir ${f.nom}`}>
                <img src={f.url} alt={`Figure ${f.nom}`} loading="lazy" />
                <span className="galerie__nom mono">{f.nom}</span>
              </button>
            ))}
          </div>
        </section>
      )}

      {agrandie && (
        <div className="visionneuse" role="dialog" aria-modal="true" aria-label={`Figure ${agrandie.nom}`} onClick={() => setAgrandie(null)}>
          <img src={agrandie.url} alt={`Figure ${agrandie.nom}`} />
          <button type="button" className="bouton visionneuse__fermer" onClick={() => setAgrandie(null)}>
            Fermer (Échap)
          </button>
        </div>
      )}
    </>
  );
}
