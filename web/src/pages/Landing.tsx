export default function Landing() {
  return (
    <main className="relative min-h-screen overflow-hidden bg-[#050507] text-white">
      <div className="mx-auto flex min-h-screen max-w-7xl flex-col items-center justify-center px-6 text-center">
        <p className="sc-eyebrow text-[#FF2E74]">Visual SPMD Tensor-Sharding Compiler</p>
        <h1 className="sc-display-xl mt-4">
          SHARD<span className="text-[#FF0F5B]">CRAFT</span>
        </h1>
        <p className="sc-body-lg mt-5 max-w-2xl">
          Compile Shardy MLIR, route 3D collectives, and watch every packet race across NVL72 and
          Ironwood 3D torus fabrics — deterministically, in your browser or against the Go engine.
        </p>
      </div>
    </main>
  );
}
