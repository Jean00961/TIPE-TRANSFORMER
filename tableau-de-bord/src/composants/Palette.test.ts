import { describe, expect, it } from "vitest";
import { filtrerCommandes, normaliser, type Commande } from "./Palette";

const commande = (id: string, libelle: string, groupe: string, motsCles?: string): Commande => ({
  id,
  libelle,
  groupe,
  icone: "accueil",
  motsCles,
  action: () => undefined,
});

describe("recherche rapide", () => {
  const commandes = [
    commande("a", "Théorie", "Séance 3"),
    commande("b", "Labo interactif", "Séance 3"),
    commande("c", "S2 · Apprendre par descente de gradient", "Autre séance", "seance 2"),
  ];

  it("ignore les accents et la casse", () => {
    expect(normaliser("Théorie ÉLAGUÉE")).toBe("theorie elaguee");
    expect(filtrerCommandes(commandes, "theorie").map((c) => c.id)).toEqual(["a"]);
  });

  it("exige tous les mots, dans n'importe quel ordre", () => {
    expect(filtrerCommandes(commandes, "gradient descente").map((c) => c.id)).toEqual(["c"]);
    expect(filtrerCommandes(commandes, "seance 3 labo").map((c) => c.id)).toEqual(["b"]);
  });

  it("renvoie tout pour une recherche vide", () => {
    expect(filtrerCommandes(commandes, "  ")).toHaveLength(3);
  });
});
