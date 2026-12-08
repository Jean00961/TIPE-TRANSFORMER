import type { IndexSeances } from "../types";

/** Les 14 séances sur une frise, colorées par phase ; un clic ouvre une séance dont la fiche existe. */
export function Parcours({ index, affichee, onSeance }: { index: IndexSeances; affichee: string; onSeance: (id: string) => void }) {
  const faites = index.seances.filter((s) => s.statut === "faite").length;
  return (
    <section className="parcours" aria-label="Avancement des 14 séances">
      <div className="parcours__tete">
        <span className="etiquette">Le parcours</span>
        <span className="discret">
          {faites} / {index.seances.length} séances faites
        </span>
      </div>
      <ol className="parcours__frise">
        {index.seances.map((s) => {
          const phase = index.phases.find((ph) => ph.numero === s.phase);
          const classes = [
            "parcours__etape",
            `phase-${s.phase}`,
            `parcours__etape--${s.statut}`,
            s.id === affichee ? "parcours__etape--affichee" : "",
            s.fiche ? "" : "parcours__etape--sans-fiche",
          ].join(" ");
          const bulle = `S${s.numero} · ${s.titre}${phase ? ` (phase ${phase.numero} : ${phase.titre})` : ""}${s.bloquante ? " · bloquante" : ""}${s.fiche ? "" : " · fiche pas encore écrite"}`;
          return (
            <li key={s.id} className={classes}>
              <button
                type="button"
                className="parcours__point"
                disabled={!s.fiche}
                onClick={() => onSeance(s.id)}
                aria-label={bulle}
                aria-current={s.id === affichee ? "step" : undefined}
              >
                <span className="parcours__num">{s.numero}</span>
                {s.bloquante && <span className="parcours__bloq" aria-hidden="true" />}
              </button>
              <span className="parcours__bulle" role="tooltip">
                {bulle}
              </span>
            </li>
          );
        })}
      </ol>
      <div className="parcours__phases" aria-hidden="true">
        {index.phases.map((ph) => (
          <span key={ph.numero} className={`parcours__phase phase-${ph.numero}`} style={{ flexGrow: index.seances.filter((s) => s.phase === ph.numero).length }}>
            {ph.titre}
          </span>
        ))}
      </div>
    </section>
  );
}
