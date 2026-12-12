export default function Home() {
  return (
    <main className="flex flex-1 flex-col items-center justify-center p-8">
      <div className="max-w-xl rounded-xl border border-slate-800 bg-[#111827] p-8 shadow-lg">
        <p className="mb-3 text-xs font-semibold uppercase tracking-wider text-amber-400">
          Research &amp; Educational Use Only — Not a Certified Medical Diagnostic Tool
        </p>
        <h1 className="mb-2 text-2xl font-semibold text-slate-100">
          Lunka Chest X-Ray Analysis Workspace
        </h1>
        <p className="text-sm leading-relaxed text-slate-400">
          Phase 0 bootstrap complete. Backend API integration and interactive Grad-CAM++
          radiograph viewer will be implemented in Phases 3 and 4.
        </p>
      </div>
    </main>
  );
}
