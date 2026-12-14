import fs from "node:fs";
import path from "node:path";
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";

const frontendRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const standaloneDir = path.join(frontendRoot, ".next", "standalone");
const standaloneNextDir = path.join(standaloneDir, ".next");

if (!fs.existsSync(path.join(standaloneDir, "server.js"))) {
  console.error("Standalone build missing. Run `pnpm build` first.");
  process.exit(1);
}

fs.mkdirSync(standaloneNextDir, { recursive: true });
fs.cpSync(path.join(frontendRoot, ".next", "static"), path.join(standaloneNextDir, "static"), {
  recursive: true,
  force: true,
});
fs.cpSync(path.join(frontendRoot, "public"), path.join(standaloneDir, "public"), {
  recursive: true,
  force: true,
});

const child = spawn(process.execPath, ["server.js"], {
  cwd: standaloneDir,
  stdio: "inherit",
  env: {
    ...process.env,
    PORT: process.env.PORT ?? "3000",
    HOSTNAME: process.env.HOSTNAME ?? "127.0.0.1",
  },
});

child.on("exit", (code) => {
  process.exit(code ?? 0);
});
