// Les figures produites par le binôme (S1/figures/*.png, S2/figures/*.png…), intégrées au build.
// Si le dossier n'est pas visible au moment du build, la liste est simplement vide.

const brutes = import.meta.glob<string>("../../../S*/figures/*.{png,jpg,jpeg,svg,webp,gif}", {
  eager: true,
  query: "?url",
  import: "default",
});

export interface Figure {
  seance: number;
  nom: string;
  url: string;
}

export const FIGURES: readonly Figure[] = Object.entries(brutes)
  .map(([chemin, url]) => {
    const m = /\/S(\d+)\/figures\/([^/]+)\.\w+$/.exec(chemin);
    return m ? { seance: Number(m[1]), nom: m[2] ?? "", url } : null;
  })
  .filter((f): f is Figure => f !== null)
  .sort((a, b) => a.seance - b.seance || a.nom.localeCompare(b.nom));

export const figuresDeLaSeance = (numero: number): Figure[] => FIGURES.filter((f) => f.seance === numero);
