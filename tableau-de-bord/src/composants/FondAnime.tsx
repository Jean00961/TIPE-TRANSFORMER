import { useEffect, useRef } from "react";
import { AdditiveBlending, BufferGeometry, Color, Float32BufferAttribute, NormalBlending, PerspectiveCamera, Points, Scene, ShaderMaterial, WebGLRenderer } from "three";
import { usePalette, type Palette } from "../visuels/couleurs";
import { hasard } from "../visuels/modeles";

// Fond du site (WebGL, three.js) : un champ de particules réparti en profondeur sur tout l'écran.
// Elles dérivent lentement, scintillent, glissent avec le défilement (les proches plus vite que
// les lointaines) et la caméra suit doucement la souris : c'est la parallaxe qui donne la profondeur.
// Quelques grosses bulles très floues, au fond, ajoutent un effet de profondeur de champ.

const CAMERA_Z = 20;
const CHAMP_VISION = 55;
const TAN_DEMI = Math.tan(((CHAMP_VISION / 2) * Math.PI) / 180);
const Z_MIN = -34;
const Z_MAX = 8;
// Écran le plus large prévu : au-delà, des particules sortent simplement du cadre.
const RAPPORT_MAX = 2.4;

const SOMMETS = /* glsl */ `
  uniform float uTemps;
  uniform float uDefilement;
  uniform float uTaille;
  uniform float uTanDemi;
  attribute float aPhase;
  attribute float aTaille;
  attribute float aTeinte;
  attribute float aAlpha;
  varying float vTeinte;
  varying float vAlpha;
  varying float vEclat;
  void main() {
    vec3 p = position;
    // Dérive lente, propre à chaque particule.
    p.x += sin(uTemps * 0.07 + aPhase * 6.2831) * 0.9;
    p.y += cos(uTemps * 0.05 + aPhase * 4.1) * 0.7;
    // Défilement : les particules proches montent plus vite que les lointaines.
    float proximite = clamp((p.z - (${Z_MIN.toFixed(1)})) / ${(Z_MAX - Z_MIN).toFixed(1)}, 0.0, 1.0);
    p.y += uDefilement * (0.15 + 0.85 * proximite);
    // On replie verticalement dans la bande visible à cette profondeur : le champ ne se vide jamais.
    float demi = (${CAMERA_Z.toFixed(1)} - p.z) * uTanDemi * 1.15;
    p.y = mod(p.y + demi, 2.0 * demi) - demi;
    vec4 mv = modelViewMatrix * vec4(p, 1.0);
    gl_Position = projectionMatrix * mv;
    vEclat = 0.55 + 0.45 * sin(uTemps * (0.8 + aPhase) + aPhase * 12.0);
    vTeinte = aTeinte;
    vAlpha = aAlpha;
    gl_PointSize = aTaille * uTaille * (${CAMERA_Z.toFixed(1)} / max(-mv.z, 0.5));
  }
`;

const FRAGMENTS = /* glsl */ `
  uniform vec3 uA;
  uniform vec3 uB;
  uniform vec3 uC;
  uniform float uOpacite;
  varying float vTeinte;
  varying float vAlpha;
  varying float vEclat;
  void main() {
    float d = length(gl_PointCoord - 0.5);
    if (d > 0.5) discard;
    float alpha = pow(smoothstep(0.5, 0.0, d), 1.8);
    vec3 couleur = vTeinte < 0.5 ? mix(uA, uB, vTeinte * 2.0) : mix(uB, uC, (vTeinte - 0.5) * 2.0);
    gl_FragColor = vec4(couleur, alpha * vAlpha * uOpacite * (0.45 + 0.55 * vEclat));
  }
`;

/** Particules (fines, nombreuses) puis bulles (grosses, rares, au fond). */
function construireChamp(nombre: number) {
  const alea = hasard(7);
  const positions: number[] = [];
  const phases: number[] = [];
  const tailles: number[] = [];
  const teintes: number[] = [];
  const alphas: number[] = [];
  const ajouter = (z: number, taille: number, alpha: number, teinte: number) => {
    // Largeur et hauteur visibles à cette profondeur : on remplit tout le cadre.
    const demiH = (CAMERA_Z - z) * TAN_DEMI * 1.15;
    const demiL = demiH * RAPPORT_MAX;
    positions.push((alea() * 2 - 1) * demiL, (alea() * 2 - 1) * demiH, z);
    phases.push(alea());
    tailles.push(taille);
    teintes.push(teinte);
    alphas.push(alpha);
  };
  for (let k = 0; k < nombre; k++) {
    const z = Z_MIN + (Z_MAX - Z_MIN) * Math.sqrt(alea());
    // Surtout de l'accent froid et de l'indigo, de rares étincelles orange.
    const teinte = alea() < 0.06 ? 0.85 + 0.15 * alea() : 0.55 * alea();
    ajouter(z, 0.9 + 2.2 * alea() ** 3, 0.55 + 0.45 * alea(), teinte);
  }
  for (let k = 0; k < 14; k++) {
    ajouter(Z_MIN + 10 * alea(), 70 + 90 * alea(), 0.05 + 0.05 * alea(), 0.2 + 0.4 * alea());
  }
  return { positions, phases, tailles, teintes, alphas };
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
      renderer = new WebGLRenderer({ canvas, antialias: false, alpha: true, powerPreference: "low-power" });
    } catch {
      // Pas de WebGL : on garde le fond en dégradé du CSS.
      canvas.style.display = "none";
      return;
    }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    renderer.setClearColor(0x000000, 0);

    const scene = new Scene();
    const camera = new PerspectiveCamera(CHAMP_VISION, 1, 0.1, 120);
    camera.position.set(0, 0, CAMERA_Z);

    // Moins de particules sur petit écran (et petit processeur graphique).
    const champ = construireChamp(window.innerWidth < 700 ? 700 : 1600);
    const geometrie = new BufferGeometry();
    geometrie.setAttribute("position", new Float32BufferAttribute(champ.positions, 3));
    geometrie.setAttribute("aPhase", new Float32BufferAttribute(champ.phases, 1));
    geometrie.setAttribute("aTaille", new Float32BufferAttribute(champ.tailles, 1));
    geometrie.setAttribute("aTeinte", new Float32BufferAttribute(champ.teintes, 1));
    geometrie.setAttribute("aAlpha", new Float32BufferAttribute(champ.alphas, 1));

    const uniformes = {
      uTemps: { value: 0 },
      uDefilement: { value: 0 },
      uTaille: { value: 1 },
      uTanDemi: { value: TAN_DEMI },
      uOpacite: { value: 1 },
      uA: { value: new Color() },
      uB: { value: new Color() },
      uC: { value: new Color() },
    };
    const materiau = new ShaderMaterial({
      uniforms: uniformes,
      vertexShader: SOMMETS,
      fragmentShader: FRAGMENTS,
      transparent: true,
      depthWrite: false,
    });
    const particules = new Points(geometrie, materiau);
    // Les particules quittent leur position d'origine (dérive, repli) : pas d'élimination hors champ.
    particules.frustumCulled = false;
    scene.add(particules);

    const reduit = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    let enCours = !reduit;

    majTheme.current = (p: Palette) => {
      uniformes.uA.value.copy(couleur(p.accent2));
      uniformes.uB.value.copy(couleur(p.accent));
      uniformes.uC.value.copy(couleur(p.classe1));
      // En clair, un mélange additif blanchirait tout : on dessine normalement, plus discret.
      materiau.blending = p.sombre ? AdditiveBlending : NormalBlending;
      materiau.needsUpdate = true;
      uniformes.uOpacite.value = p.sombre ? 0.95 : 0.45;
      if (!enCours) renderer.render(scene, camera);
    };

    const ajuster = () => {
      const l = window.innerWidth;
      const h = window.innerHeight;
      renderer.setSize(l, h, false);
      camera.aspect = l / h;
      camera.updateProjectionMatrix();
      uniformes.uTaille.value = Math.min(1.5, Math.max(0.8, h / 800)) * renderer.getPixelRatio() * 2.8;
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
    let defilement = window.scrollY;
    const image = (t: number) => {
      const dt = Math.min(0.05, (t - avant) / 1000);
      avant = t;
      temps += dt;
      // Défilement amorti : le champ glisse avec un peu d'inertie.
      defilement += (window.scrollY - defilement) * 0.08;
      uniformes.uTemps.value = temps;
      uniformes.uDefilement.value = defilement * 0.012;
      souris.cx += (souris.x - souris.cx) * 0.035;
      souris.cy += (souris.y - souris.cy) * 0.035;
      camera.position.x = souris.cx * 2.2;
      camera.position.y = -souris.cy * 1.4;
      camera.lookAt(0, 0, -10);
      renderer.render(scene, camera);
      id = requestAnimationFrame(image);
    };
    if (enCours) id = requestAnimationFrame(image);

    // Onglet caché : on arrête la boucle.
    const visibilite = () => {
      if (reduit) return;
      if (document.hidden) {
        enCours = false;
        cancelAnimationFrame(id);
      } else if (!enCours) {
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
      geometrie.dispose();
      materiau.dispose();
      renderer.dispose();
      majTheme.current = null;
    };
  }, []);

  useEffect(() => {
    majTheme.current?.(palette);
  }, [palette]);

  return <canvas ref={toile} className="fond-anime" aria-hidden="true" />;
}
