import { describe, expect, it } from "vitest";
import { CATALOGUE, COMPOSANTS } from "./registre";

describe("registre des visuels", () => {
  it("associe un composant à chaque visuel du catalogue, et rien de plus", () => {
    expect(Object.keys(COMPOSANTS).sort()).toEqual(CATALOGUE.map((v) => v.nom).sort());
  });
});
