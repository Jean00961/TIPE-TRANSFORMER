import { useId } from "react";

/**
 * Logo du site : un « T » dessiné par l'attention. Trois jetons forment la barre du T,
 * et leurs liens d'attention (plus ou moins épais selon leur poids) convergent vers
 * la requête, en bas : c'est le mécanisme du Transformer.
 * Même dessin que public/favicon.svg (l'icône de l'onglet).
 */
export function Logo({ taille = 38 }: { taille?: number }) {
  const id = useId().replace(/:/g, "");
  return (
    <svg className="logo" viewBox="0 0 48 48" width={taille} height={taille} aria-hidden="true">
      <defs>
        <linearGradient id={`${id}-fond`} x1="6" y1="4" x2="44" y2="46" gradientUnits="userSpaceOnUse">
          <stop offset="0" stopColor="#4f46e5" />
          <stop offset="0.55" stopColor="#7c3aed" />
          <stop offset="1" stopColor="#0891b2" />
        </linearGradient>
        <linearGradient id={`${id}-reflet`} x1="24" y1="2" x2="24" y2="26" gradientUnits="userSpaceOnUse">
          <stop offset="0" stopColor="#fff" stopOpacity="0.32" />
          <stop offset="1" stopColor="#fff" stopOpacity="0" />
        </linearGradient>
        <radialGradient id={`${id}-halo`} cx="24" cy="35" r="10" gradientUnits="userSpaceOnUse">
          <stop offset="0" stopColor="#fde68a" stopOpacity="0.9" />
          <stop offset="1" stopColor="#fde68a" stopOpacity="0" />
        </radialGradient>
      </defs>
      <rect x="1" y="1" width="46" height="46" rx="13" fill={`url(#${id}-fond)`} />
      <rect x="1" y="1" width="46" height="46" rx="13" fill={`url(#${id}-reflet)`} />
      <rect x="1.5" y="1.5" width="45" height="45" rx="12.5" fill="none" stroke="#fff" strokeOpacity="0.22" />
      {/* Barre du T : la suite de jetons */}
      <path d="M12 14h24" stroke="#fff" strokeOpacity="0.35" strokeWidth="2" strokeLinecap="round" />
      {/* Liens d'attention vers la requête, épaisseur = poids */}
      <g fill="none" stroke="#fff" strokeLinecap="round">
        <path d="M12 14C12 24 24 22 24 33" strokeWidth="1.8" strokeOpacity="0.6" />
        <path d="M24 14V33" strokeWidth="3.4" />
        <path d="M36 14C36 24 24 22 24 33" strokeWidth="2.4" strokeOpacity="0.8" />
      </g>
      <circle cx="24" cy="35" r="9" fill={`url(#${id}-halo)`} />
      <g fill="#fff">
        <circle cx="12" cy="14" r="3.3" />
        <circle cx="24" cy="14" r="3.3" />
        <circle cx="36" cy="14" r="3.3" />
      </g>
      <circle cx="24" cy="35" r="4.2" fill="#fff" />
      <circle cx="24" cy="35" r="1.9" fill="#7c3aed" />
    </svg>
  );
}
