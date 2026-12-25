import Hero from '../components/landing/Hero';
import EcosystemStrip from '../components/landing/EcosystemStrip';
import EngineFlow from '../components/landing/EngineFlow';
import BentoHub from '../components/landing/BentoHub';
import PresetMarquee from '../components/landing/PresetMarquee';
import AuthorityCounter from '../components/landing/AuthorityCounter';
import PowerOfPrecision from '../components/landing/PowerOfPrecision';
import CapabilitiesBento from '../components/landing/CapabilitiesBento';
import FaqSection from '../components/landing/FaqSection';
import SiteFooter from '../components/landing/SiteFooter';
import HowItWorks from '../components/landing/HowItWorks';
import ManifestoBand from '../components/landing/Manifesto';
import { Navbar } from '../components/landing/Navbar';
import { ObsidianGrid } from '../components/motion/ObsidianGrid';

export default function Landing() {
  return (
    <div className="relative min-h-screen overflow-x-clip bg-[#050507] text-white">
      <ObsidianGrid fixed />
      <Navbar />
      <main className="relative z-10">
        <Hero />
        <ManifestoBand />
        <EcosystemStrip />
        <EngineFlow />
        <HowItWorks />
        <BentoHub />
        <PresetMarquee />
        <AuthorityCounter />
        <PowerOfPrecision />
        <CapabilitiesBento />
        <FaqSection />
      </main>
      <SiteFooter />
    </div>
  );
}
