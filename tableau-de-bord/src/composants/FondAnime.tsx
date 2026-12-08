import { useEffect, useRef } from "react";
import {
  AdditiveBlending,
  BufferGeometry,
  Color,
  Float32BufferAttribute,
  Group,
  LineSegments,
  NormalBlending,
  PerspectiveCamera,
  Points,
  Scene,
  ShaderMaterial,
  WebGLRenderer,
} from "three";
import { usePalette, type Palette } from "../visuels/couleurs";
import { gaussien, hasard } from "../visuels/modeles";

// Fond du site : un réseau de neurones en 3D (WebGL, three.js). Des couches de neurones alignées
// dans la profondeur, reliées par des connexions où circulent des signaux. Il tourne lentement,
// suit la souris et pivote quand on fait défiler la page.

const COUCHES = [70, 120, 150, 150, 120, 80, 40];
const ECART_COUCHES = 2.7;

const SOMMETS_POINTS = /* glsl */ `
  uniform float uTemps;
  uniform float uTaille;
  attribute float aCouche;
  attribute float aPhase;
  attribute float aTaille;
  varying float vCouche;
  varying float vEclat;
  varying float vProf;
  void main() {
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * mv;
    vEclat = 0.6 + 0.4 * sin(uTemps * 1.4 + aPhase * 6.2831);
    vCouche = aCouche;
    vProf = -mv.z;
    // Environ 6 à 16 px à la distance de la caméra (20), plus gros devant, plus petits au fond.
    gl_PointSize = aTaille * uTaille * 5.5 * (0.75 + 0.25 * vEclat) * (20.0 / max(vProf, 0.1));
  }
`;

const FRAGMENTS_POINTS = /* glsl */ `
  uniform vec3 uA;
  uniform vec3 uB;
  uniform vec3 uC;
  uniform float uOpacite;
  varying float vCouche;
  varying float vEclat;
  varying float vProf;
  void main() {
    float d = length(gl_PointCoord - 0.5);
    if (d > 0.5) discard;
    float alpha = pow(smoothstep(0.5, 0.0, d), 1.5);
    vec3 couleur = vCouche < 0.5 ? mix(uA, uB, vCouche * 2.0) : mix(uB, uC, (vCouche - 0.5) * 2.0);
    float brume = clamp(1.0 - (vProf - 9.0) / 24.0, 0.12, 1.0);
    gl_FragColor = vec4(couleur, alpha * uOpacite * brume * (0.55 + 0.45 * vEclat));
  }
`;

const SOMMETS_LIGNES = /* glsl */ `
  attribute float aCouche;
  varying float vCouche;
  varying float vProf;
  void main() {
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * mv;
    vCouche = aCouche;
    vProf = -mv.z;
  }
`;

const FRAGMENTS_LIGNES = /* glsl */ `
  uniform vec3 uA;
  uniform vec3 uB;
  uniform vec3 uC;
  uniform float uOpacite;
  varying float vCouche;
  varying float vProf;
  void main() {
    vec3 couleur = vCouche < 0.5 ? mix(uA, uB, vCouche * 2.0) : mix(uB, uC, (vCouche - 0.5) * 2.0);
    float brume = clamp(1.0 - (vProf - 9.0) / 24.0, 0.08, 1.0);
    gl_FragColor = vec4(couleur, uOpacite * brume);
  }
`;

const SOMMETS_SIGNAUX = /* glsl */ `
  uniform float uTemps;
  uniform float uTaille;
  attribute vec3 aArrivee;
  attribute float aDecalage;
  attribute float aVitesse;
  attribute float aCouche;
  varying float vCouche;
  varying float vVie;
  varying float vProf;
  void main() {
    float t = fract(uTemps * aVitesse + aDecalage);
    vec3 p = mix(position, aArrivee, t);
    vec4 mv = modelViewMatrix * vec4(p, 1.0);
    gl_Position = projectionMatrix * mv;
    vVie = sin(t * 3.14159);
    vCouche = aCouche;
    vProf = -mv.z;
    gl_PointSize = uTaille * 13.0 * vVie * (20.0 / max(vProf, 0.1));
  }
`;

const FRAGMENTS_SIGNAUX = /* glsl */ `
  uniform vec3 uB;
  uniform vec3 uC;
  uniform float uOpacite;
  varying float vCouche;
  varying float vVie;
  varying float vProf;
  void main() {
    float d = length(gl_PointCoord - 0.5);
    if (d > 0.5) discard;
    float alpha = pow(smoothstep(0.5, 0.0, d), 2.0);
    vec3 couleur = mix(uB, uC, vCouche);
    float brume = clamp(1.0 - (vProf - 9.0) / 24.0, 0.15, 1.0);
    gl_FragColor = vec4(couleur, alpha * vVie * uOpacite * brume);
  }
`;

interface Neurone {
  p: [number, number, number];
  couche: number;
}

/** Positions des neurones : chaque couche est un disque (gaussien) perpendiculaire à l'axe x. */
function construireReseau() {
  const alea = hasard(2024);
  const neurones: Neurone[][] = COUCHES.map((n, c) => {
    const x = (c - (COUCHES.length - 1) / 2) * ECART_COUCHES;
    const rayon = 2 + 3.2 * Math.sin((Math.PI * (c + 0.5)) / COUCHES.length);
    return Array.from({ length: n }, () => {
      const r = rayon * Math.sqrt(alea());
      const a = alea() * 2 * Math.PI;
      return { p: [x + 0.25 * gaussien(alea), r * Math.cos(a), r * Math.sin(a)], couche: c / (COUCHES.length - 1) };
    });
  });
  // Connexions : chaque neurone vers son plus proche voisin de la couche suivante, parfois un second.
  const liens: [Neurone, Neurone][] = [];
  for (let c = 0; c + 1 < neurones.length; c++) {
    const suivante = neurones[c + 1] ?? [];
    for (const a of neurones[c] ?? []) {
      const tries = suivante
        .map((b) => ({ b, d: (a.p[1] - b.p[1]) ** 2 + (a.p[2] - b.p[2]) ** 2 + 0.6 * alea() }))
        .sort((u, v) => u.d - v.d)
        .slice(0, alea() < 0.45 ? 2 : 1);
      for (const { b } of tries) liens.push([a, b]);
    }
  }
  return { neurones: neurones.flat(), liens, alea };
}

const couleur = (hex: string) => new Color(hex);

export default function FondAnime() {
  const toile = useRef<HTMLCanvasElement>(null);
  const palette = usePalette();
  const majTheme = useRef<((p: Palette) => void) | null>(null);

  useEffect(() => {
    const canvas = toile.current;
    if (!canvas) return;
    let renderer: WebGLRenderer;
    try {
      renderer = new WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: "low-power" });
    } catch {
      // Pas de WebGL : on garde le fond en dégradé du CSS.
      canvas.style.display = "none";
      return;
    }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    renderer.setClearColor(0x000000, 0);

    const scene = new Scene();
    const camera = new PerspectiveCamera(52, 1, 0.1, 100);
    camera.position.set(0, 0, 15);
    const groupe = new Group();
    scene.add(groupe);

    const { neurones, liens, alea } = construireReseau();

    const opacites = { points: { value: 0.9 }, lignes: { value: 0.12 }, signaux: { value: 1 } };
    const uniformes = {
      uTemps: { value: 0 },
      uTaille: { value: 1 },
      uA: { value: new Color() },
      uB: { value: new Color() },
      uC: { value: new Color() },
    };

    // Neurones
    const gPoints = new BufferGeometry();
    gPoints.setAttribute("position", new Float32BufferAttribute(neurones.flatMap((n) => n.p), 3));
    gPoints.setAttribute("aCouche", new Float32BufferAttribute(neurones.map((n) => n.couche), 1));
    gPoints.setAttribute("aPhase", new Float32BufferAttribute(neurones.map(() => alea()), 1));
    gPoints.setAttribute("aTaille", new Float32BufferAttribute(neurones.map(() => 0.9 + 1.6 * alea() ** 2), 1));
    const mPoints = new ShaderMaterial({
      uniforms: { ...uniformes, uOpacite: opacites.points },
      vertexShader: SOMMETS_POINTS,
      fragmentShader: FRAGMENTS_POINTS,
      transparent: true,
      depthWrite: false,
    });
    groupe.add(new Points(gPoints, mPoints));

    // Connexions
    const gLignes = new BufferGeometry();
    gLignes.setAttribute("position", new Float32BufferAttribute(liens.flatMap(([a, b]) => [...a.p, ...b.p]), 3));
    gLignes.setAttribute("aCouche", new Float32BufferAttribute(liens.flatMap(([a, b]) => [a.couche, b.couche]), 1));
    const mLignes = new ShaderMaterial({
      uniforms: { ...uniformes, uOpacite: opacites.lignes },
      vertexShader: SOMMETS_LIGNES,
      fragmentShader: FRAGMENTS_LIGNES,
      transparent: true,
      depthWrite: false,
    });
    groupe.add(new LineSegments(gLignes, mLignes));

    // Signaux qui voyagent le long d'une partie des connexions
    const choisis = liens.filter(() => alea() < 0.22);
    const gSignaux = new BufferGeometry();
    gSignaux.setAttribute("position", new Float32BufferAttribute(choisis.flatMap(([a]) => a.p), 3));
    gSignaux.setAttribute("aArrivee", new Float32BufferAttribute(choisis.flatMap(([, b]) => b.p), 3));
    gSignaux.setAttribute("aDecalage", new Float32BufferAttribute(choisis.map(() => alea()), 1));
    gSignaux.setAttribute("aVitesse", new Float32BufferAttribute(choisis.map(() => 0.18 + 0.35 * alea()), 1));
    gSignaux.setAttribute("aCouche", new Float32BufferAttribute(choisis.map(([a]) => a.couche), 1));
    const mSignaux = new ShaderMaterial({
      uniforms: { ...uniformes, uOpacite: opacites.signaux },
      vertexShader: SOMMETS_SIGNAUX,
      fragmentShader: FRAGMENTS_SIGNAUX,
      transparent: true,
      depthWrite: false,
    });
    const signaux = new Points(gSignaux, mSignaux);
    signaux.frustumCulled = false;
    groupe.add(signaux);

    const reduit = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    let enCours = true;

    majTheme.current = (p: Palette) => {
      uniformes.uA.value.copy(couleur(p.accent2));
      uniformes.uB.value.copy(couleur(p.accent));
      uniformes.uC.value.copy(couleur(p.classe1));
      // En clair, un mélange additif blanchirait tout : on dessine normalement, plus discret.
      const melange = p.sombre ? AdditiveBlending : NormalBlending;
      for (const m of [mPoints, mLignes, mSignaux]) {
        m.blending = melange;
        m.needsUpdate = true;
      }
      opacites.points.value = p.sombre ? 0.95 : 0.5;
      opacites.lignes.value = p.sombre ? 0.13 : 0.07;
      opacites.signaux.value = p.sombre ? 1 : 0.75;
      if (reduit || !enCours) renderer.render(scene, camera);
    };

    let decalage = 0;
    const ajuster = () => {
      const l = window.innerWidth;
      const h = window.innerHeight;
      renderer.setSize(l, h, false);
      camera.aspect = l / h;
      // Sur écran étroit, on recule pour garder tout le réseau.
      camera.position.z = l < 700 ? 27 : 19;
      // Sur grand écran, le réseau se place à droite, dans la marge du contenu.
      decalage = l > 1100 ? 3.5 : 0;
      groupe.position.x = decalage;
      camera.updateProjectionMatrix();
      uniformes.uTaille.value = Math.min(1.6, Math.max(0.8, h / 700)) * renderer.getPixelRatio();
      renderer.render(scene, camera);
    };
    ajuster();
    window.addEventListener("resize", ajuster);

    const souris = { x: 0, y: 0, cx: 0, cy: 0 };
    const bouge = (e: PointerEvent) => {
      souris.x = (e.clientX / window.innerWidth) * 2 - 1;
      souris.y = (e.clientY / window.innerHeight) * 2 - 1;
    };
    window.addEventListener("pointermove", bouge, { passive: true });

    let id = 0;
    let avant = performance.now();
    let temps = 0;
    const image = (t: number) => {
      const dt = Math.min(0.05, (t - avant) / 1000);
      avant = t;
      temps += dt;
      uniformes.uTemps.value = temps;
      // Inertie : la caméra rejoint la souris en douceur.
      souris.cx += (souris.x - souris.cx) * 0.04;
      souris.cy += (souris.y - souris.cy) * 0.04;
      const defilement = window.scrollY;
      // Vue de trois quarts qui oscille : on voit les couches de face et de profil, jamais pile de côté.
      groupe.rotation.y = -0.9 + 0.45 * Math.sin(temps * 0.06) + defilement * 0.0008 + souris.cx * 0.25;
      groupe.rotation.x = 0.18 + souris.cy * 0.15;
      groupe.position.set(decalage, defilement * 0.0012, 0);
      camera.position.x = souris.cx * 0.8;
      camera.lookAt(decalage * 0.6, 0, 0);
      renderer.render(scene, camera);
      id = requestAnimationFrame(image);
    };
    if (!reduit) id = requestAnimationFrame(image);

    // Onglet caché : on arrête la boucle (le navigateur le fait déjà, on évite aussi le rattrapage).
    const visibilite = () => {
      if (document.hidden) {
        enCours = false;
        cancelAnimationFrame(id);
      } else if (!reduit) {
        enCours = true;
        avant = performance.now();
        id = requestAnimationFrame(image);
      }
    };
    document.addEventListener("visibilitychange", visibilite);

    return () => {
      cancelAnimationFrame(id);
      window.removeEventListener("resize", ajuster);
      window.removeEventListener("pointermove", bouge);
      document.removeEventListener("visibilitychange", visibilite);
      for (const g of [gPoints, gLignes, gSignaux]) g.dispose();
      for (const m of [mPoints, mLignes, mSignaux]) m.dispose();
      renderer.dispose();
      majTheme.current = null;
    };
  }, []);

  useEffect(() => {
    majTheme.current?.(palette);
  }, [palette]);

  return <canvas ref={toile} className="fond-anime" aria-hidden="true" />;
}
