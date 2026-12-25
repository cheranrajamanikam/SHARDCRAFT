import Hero from '../components/landing/Hero';
import { Navbar } from '../components/landing/Navbar';
import { ObsidianGrid } from '../components/motion/ObsidianGrid';

export default function Landing() {
  return (
    <div className="relative min-h-screen overflow-x-clip bg-[#050507] text-white">
      <ObsidianGrid fixed />
      <Navbar />
      <main className="relative z-10">
        <Hero />
      </main>
    </div>
  );
}
