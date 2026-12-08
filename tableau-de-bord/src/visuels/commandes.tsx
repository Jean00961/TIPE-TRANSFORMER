import { useId, type CSSProperties, type ReactNode } from "react";
import { EnLigne } from "../texte/Texte";

/** Curseur avec son libellé (KaTeX permis) et sa valeur affichée. */
export function Curseur({
  libelle,
  valeur,
  min,
  max,
  pas,
  onChange,
  format = (v) => v.toFixed(2),
}: {
  libelle: string;
  valeur: number;
  min: number;
  max: number;
  pas: number;
  onChange: (v: number) => void;
  format?: (v: number) => string;
}) {
  const id = useId();
  const ratio = max > min ? ((valeur - min) / (max - min)) * 100 : 0;
  return (
    <div className="curseur">
      <label htmlFor={id} className="curseur__libelle">
        <EnLigne texte={libelle} />
      </label>
      <input
        id={id}
        type="range"
        min={min}
        max={max}
        step={pas}
        value={valeur}
        onChange={(e) => onChange(Number(e.target.value))}
        style={{ "--remplissage": `${ratio}%` } as CSSProperties}
      />
      <output htmlFor={id} className="curseur__valeur">
        {format(valeur)}
      </output>
    </div>
  );
}

/** Boutons à choix unique (segmentés). */
export function Choix<T extends string>({
  options,
  valeur,
  onChange,
  libelle,
}: {
  options: { valeur: T; libelle: string }[];
  valeur: T;
  onChange: (v: T) => void;
  libelle: string;
}) {
  return (
    <div className="choix" role="radiogroup" aria-label={libelle}>
      {options.map((o) => (
        <button
          key={o.valeur}
          type="button"
          role="radio"
          aria-checked={o.valeur === valeur}
          className={`choix__option ${o.valeur === valeur ? "choix__option--actif" : ""}`}
          onClick={() => onChange(o.valeur)}
        >
          <EnLigne texte={o.libelle} />
        </button>
      ))}
    </div>
  );
}

export function Bascule({ libelle, coche, onChange }: { libelle: string; coche: boolean; onChange: (v: boolean) => void }) {
  return (
    <label className="bascule">
      <input type="checkbox" checked={coche} onChange={(e) => onChange(e.target.checked)} />
      <span className="bascule__piste" aria-hidden="true" />
      <span>
        <EnLigne texte={libelle} />
      </span>
    </label>
  );
}

export function Commandes({ children }: { children: ReactNode }) {
  return <div className="commandes">{children}</div>;
}

/** Une mesure mise en valeur sous la toile. */
export function Mesure({ libelle, valeur, ton }: { libelle: string; valeur: ReactNode; ton?: "ok" | "alerte" | "accent" }) {
  return (
    <div className={`mesure ${ton ? `mesure--${ton}` : ""}`}>
      <span className="mesure__libelle">
        <EnLigne texte={libelle} />
      </span>
      <span className="mesure__valeur">{valeur}</span>
    </div>
  );
}

export function Mesures({ children }: { children: ReactNode }) {
  return <div className="mesures">{children}</div>;
}

/** Nombre à la française : virgule décimale. */
export const nombre = (v: number, chiffres = 2): string =>
  Number.isFinite(v) ? v.toFixed(chiffres).replace(".", ",").replace("-", "−") : "∞";

/** Phrase d'explication sous un visuel (KaTeX permis). */
export function Note({ texte }: { texte: string }) {
  return (
    <p className="visuel-note">
      <EnLigne texte={texte} />
    </p>
  );
}
