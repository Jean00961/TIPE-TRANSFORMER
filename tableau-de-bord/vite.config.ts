import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react()],
  // Les figures du dépôt (S1/figures…) sont hors du dossier du site : on autorise le serveur de dev à les lire.
  server: { fs: { allow: [".."] } },
});
