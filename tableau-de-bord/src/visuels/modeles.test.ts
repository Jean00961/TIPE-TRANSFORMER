import { describe, expect, it } from "vitest";
import catalogue from "./catalogue.json";
import { projeter, tourner } from "./espace3d";
import {
  borneNovikoff,
  bienClasses,
  coutMlp,
  creerMlp,
  deriveeTest,
  differenceAvant,
  differenceCentree,
  ecartsParCouche,
  etapePerceptron,
  fonctionTest,
  hasard,
  jeu2D,
  masqueElagage,
  normeConservee,
  nuageSeparable,
  pasMlp,
  poidsAttention,
  porteLogique,
  precision,
  softmax,
  surfaceDeCout,
  trajectoire,
  type Droite,
} from "./modeles";
import { creerRepere, depuisPx, pasGraduation, tracerNiveau } from "./plan2d";

describe("hasard", () => {
  it("est reproductible et reste dans [0, 1[", () => {
    const a = hasard(5);
    const b = hasard(5);
    for (let k = 0; k < 100; k++) {
      const v = a();
      expect(v).toBe(b());
      expect(v).toBeGreaterThanOrEqual(0);
      expect(v).toBeLessThan(1);
    }
  });
});

describe("perceptron", () => {
  const apprendre = (porte: "ET" | "OU" | "XOR", eta: number) => {
    const jeu = porteLogique(porte);
    let d: Droite = { w: [0, 0], b: 0 };
    let corrections = 0;
    for (let epoque = 0; epoque < 50; epoque++) {
      jeu.x.forEach((x, i) => {
        const r = etapePerceptron(d, x, jeu.y[i] ?? 0, eta);
        d = r.droite;
        if (r.correction) corrections++;
      });
    }
    return { d, jeu, corrections };
  };

  it("apprend ET et OU", () => {
    for (const porte of ["ET", "OU"] as const) {
      const { d, jeu } = apprendre(porte, 1);
      expect(bienClasses(d, jeu)).toBe(4);
    }
  });

  it("ne classe jamais les 4 points de XOR", () => {
    const { d, jeu } = apprendre("XOR", 1);
    expect(bienClasses(d, jeu)).toBeLessThan(4);
  });

  it("fait le même nombre de corrections quel que soit eta, en partant de w = 0", () => {
    // Pas exacts en binaire : aucun arrondi ne vient perturber les cas d'égalité z = 0.
    expect(apprendre("ET", 0.25).corrections).toBe(apprendre("ET", 1).corrections);
    // Nuage aléatoire : pas de point pile sur la droite, donc vrai aussi pour eta = 0,1.
    const n = nuageSeparable(30, 0.1, 8);
    const corrections = (eta: number) => {
      let d: Droite = { w: [0, 0], b: 0 };
      let c = 0;
      for (let epoque = 0; epoque < 200; epoque++) {
        n.x.forEach((x, i) => {
          const r = etapePerceptron(d, x, n.y[i] ?? 0, eta);
          d = r.droite;
          if (r.correction) c++;
        });
      }
      return c;
    };
    expect(corrections(0.1)).toBe(corrections(1));
  });

  it("respecte la borne de Novikoff sur un nuage séparable", () => {
    const n = nuageSeparable(40, 0.1, 3);
    const { borne, gamma } = borneNovikoff(n, n.separatrice);
    expect(gamma).toBeGreaterThan(0);
    let d: Droite = { w: [0, 0], b: 0 };
    let corrections = 0;
    for (let epoque = 0; epoque < 500; epoque++) {
      n.x.forEach((x, i) => {
        const r = etapePerceptron(d, x, n.y[i] ?? 0, 1);
        d = r.droite;
        if (r.correction) corrections++;
      });
    }
    expect(bienClasses(d, n)).toBe(n.x.length);
    expect(corrections).toBeLessThanOrEqual(borne);
  });
});

describe("MLP", () => {
  it("apprend XOR et fait baisser le coût", () => {
    const jeu = porteLogique("XOR");
    const m = creerMlp([2, 8, 1], "tanh", 1);
    const avant = coutMlp(m, jeu);
    for (let k = 0; k < 3000; k++) pasMlp(m, jeu, 0.5);
    expect(coutMlp(m, jeu)).toBeLessThan(avant);
    expect(precision(m, jeu)).toBe(1);
  });

  it("a un gradient qui correspond aux différences finies", () => {
    // Un pas minuscule de descente doit faire baisser le coût d'environ η‖∇L‖².
    const jeu = jeu2D("cercles", 40, 2);
    const m = creerMlp([2, 5, 1], "tanh", 3);
    const c0 = coutMlp(m, jeu);
    const w = m.W[0]?.[0];
    if (!w) throw new Error("réseau mal formé");
    const v = w[0] ?? 0;
    const eps = 1e-6;
    w[0] = v + eps;
    const cPlus = coutMlp(m, jeu);
    w[0] = v - eps;
    const cMoins = coutMlp(m, jeu);
    w[0] = v;
    const numerique = (cPlus - cMoins) / (2 * eps);
    // Le gradient analytique se lit dans la variation du poids après un pas de taille 1.
    const copie = structuredClone(m);
    pasMlp(copie, jeu, 1);
    const analytique = v - (copie.W[0]?.[0]?.[0] ?? 0);
    expect(Math.abs(analytique - numerique)).toBeLessThan(1e-6);
    expect(coutMlp(m, jeu)).toBe(c0);
  });
});

describe("initialisation", () => {
  it("garde le signal avec He, l'éteint avec des poids trop petits", () => {
    const he = ecartsParCouche(15, 48, Math.SQRT2, 64, 1);
    const petit = ecartsParCouche(15, 48, 0.5, 64, 1);
    const rapportHe = (he.at(-1) ?? 0) / (he[0] ?? 1);
    expect(rapportHe).toBeGreaterThan(0.1);
    expect(rapportHe).toBeLessThan(10);
    expect((petit.at(-1) ?? 1) / (petit[0] ?? 1)).toBeLessThan(1e-4);
  });
});

describe("softmax et attention", () => {
  it("somme à 1 et ne dépend que des écarts", () => {
    const p = softmax([1, 2, 3]);
    expect(p.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
    softmax([101, 102, 103]).forEach((v, k) => expect(v).toBeCloseTo(p[k] ?? 0, 12));
  });

  it("ne déborde pas sur de grands scores", () => {
    expect(softmax([1000, 0]).every(Number.isFinite)).toBe(true);
  });

  it("donne des lignes stochastiques, nulles au-dessus de la diagonale avec le masque", () => {
    const A = poidsAttention(["le", "chat", "dort", "ici"], { causal: true, temperature: 1, graine: 1 });
    A.forEach((ligne, i) => {
      expect(ligne.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 10);
      ligne.forEach((v, j) => {
        if (j > i) expect(v).toBe(0);
      });
    });
  });
});

describe("élagage", () => {
  it("retire la bonne part, et la magnitude garde plus de norme que le hasard", () => {
    const alea = hasard(4);
    const w = Array.from({ length: 200 }, () => alea() * 2 - 1);
    const mag = masqueElagage(w, 0.5, "magnitude", 1);
    const hasardM = masqueElagage(w, 0.5, "hasard", 1);
    expect(mag.filter(Boolean).length).toBe(100);
    expect(hasardM.filter(Boolean).length).toBe(100);
    expect(normeConservee(w, mag)).toBeGreaterThan(normeConservee(w, hasardM));
  });
});

describe("descente de gradient", () => {
  it("fait baisser le coût logistique et diverge sur la vallée si eta est trop grand", () => {
    const s = surfaceDeCout("logistique");
    const chemin = trajectoire(s, [-3, 3], 2, 60);
    expect(s.f(chemin.at(-1) ?? [0, 0])).toBeLessThan(s.f([-3, 3]));
    const v = surfaceDeCout("vallee");
    expect(trajectoire(v, [-2, 1], 0.3, 60).length).toBe(61);
    expect(trajectoire(v, [-2, 1], 0.8, 60).length).toBeLessThan(61);
  });

  it("a des gradients exacts", () => {
    for (const nom of ["logistique", "vallee", "deux_creux"] as const) {
      const s = surfaceDeCout(nom);
      const w: [number, number] = [0.7, -0.4];
      const g = s.gradient(w);
      const e = 1e-6;
      expect(g[0]).toBeCloseTo((s.f([w[0] + e, w[1]]) - s.f([w[0] - e, w[1]])) / (2 * e), 6);
      expect(g[1]).toBeCloseTo((s.f([w[0], w[1] + e]) - s.f([w[0], w[1] - e])) / (2 * e), 6);
    }
  });
});

describe("différences finies", () => {
  it("la formule centrée est bien plus précise que la formule avant", () => {
    const e = 1e-3;
    const errC = Math.abs(differenceCentree(fonctionTest, 0.6, e) - deriveeTest(0.6));
    const errA = Math.abs(differenceAvant(fonctionTest, 0.6, e) - deriveeTest(0.6));
    expect(errC).toBeLessThan(errA / 100);
  });
});

describe("outils de dessin", () => {
  it("projette le centre de la scène au centre de la toile", () => {
    const p = projeter([0, 0, 0], { lacet: 0.4, tangage: 0.6, zoom: 1 }, 400, 300);
    expect(p.x).toBeCloseTo(200, 9);
    expect(p.y).toBeCloseTo(150, 9);
  });

  it("fait tourner la scène dans le sens où on la tire", () => {
    // Le point de la scène le plus proche de la caméra (sa « face avant ») doit suivre la main.
    const coins: [number, number, number][] = [];
    for (const x of [-1, 0, 1]) for (const y of [-1, 0, 1]) coins.push([x, y, 0]);
    for (const lacet of [-2, -0.7, 0, 0.4, 1.5, 3]) {
      const cam = { lacet, tangage: 0.55, zoom: 1 };
      const avant = coins.reduce((a, b) => (projeter(b, cam, 400, 300).prof > projeter(a, cam, 400, 300).prof ? b : a));
      const depart = projeter(avant, cam, 400, 300);
      expect(projeter(avant, tourner(cam, 20, 0), 400, 300).x).toBeGreaterThan(depart.x);
      expect(projeter(avant, tourner(cam, -20, 0), 400, 300).x).toBeLessThan(depart.x);
      expect(projeter(avant, tourner(cam, 0, 20), 400, 300).y).toBeGreaterThan(depart.y);
    }
  });

  it("choisit des pas de graduation ronds", () => {
    expect(pasGraduation(10, 5)).toBe(2);
    expect(pasGraduation(1, 5)).toBeCloseTo(0.2, 12);
    expect(pasGraduation(13, 6)).toBe(2);
  });
});

describe("catalogue", () => {
  it("a des noms uniques", () => {
    const noms = catalogue.map((v) => v.nom);
    expect(new Set(noms).size).toBe(noms.length);
  });
});

describe("ligne de niveau", () => {
  it("trace le cercle x² + y² = 1 là où il faut", () => {
    const segments: [number, number][] = [];
    const ctx = {
      save() {},
      restore() {},
      beginPath() {},
      stroke() {},
      moveTo(x: number, y: number) {
        segments.push([x, y]);
      },
      lineTo(x: number, y: number) {
        segments.push([x, y]);
      },
    } as unknown as CanvasRenderingContext2D;
    const r = creerRepere(200, 200, { xmin: -2, xmax: 2, ymin: -2, ymax: 2 }, [0, 0, 0, 0]);
    tracerNiveau(ctx, r, (x, y) => x * x + y * y, 1, "#000", 1, 60);
    expect(segments.length).toBeGreaterThan(100);
    for (const [px, py] of segments) {
      const [x, y] = depuisPx(r, px, py);
      expect(Math.abs(Math.hypot(x, y) - 1)).toBeLessThan(0.02);
    }
  });
});
