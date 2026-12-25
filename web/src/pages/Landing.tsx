import { Navbar } from '../components/landing/Navbar';
import { ObsidianGrid } from '../components/motion/ObsidianGrid';

export default function Landing() {
  return (
    <div className="relative min-h-screen overflow-x-clip bg-[#050507] text-white">
      <ObsidianGrid fixed />
      <Navbar />
      <main className="relative z-10">
        <section className="relative mx-auto flex min-h-[70vh] max-w-[1320px] flex-col items-center justify-center px-6 pt-28 text-center">
          <p className="sc-eyebrow text-[#FF2E74]">Visual SPMD Tensor-Sharding Compiler</p>
          <h1 className="sc-display-xl mt-4">
            SHARD<span className="text-[#FF0F5B]">CRAFT</span>
          </h1>
          <p className="sc-body-lg mt-5 max-w-2xl">
            Compile Shardy MLIR, route 3D collectives, and watch every packet race across NVL72 and
            Ironwood 3D torus fabrics.
          </p>
        </section>
      </main>
    </div>
  );
}
