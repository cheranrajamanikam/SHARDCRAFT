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
import { ScrollProgress, SectionReveal } from '../components/motion/ScrollReveal';

export default function Landing() {
  return (
    <div className="relative min-h-screen overflow-x-clip bg-[#050507] text-white">
      <a
        href="#landing-main"
        className="sr-only focus:not-sr-only focus:fixed focus:left-4 focus:top-4 focus:z-[100] focus:rounded-full focus:bg-[#FF0F5B] focus:px-4 focus:py-2 focus:text-sm focus:font-semibold focus:text-white"
      >
        Skip to landing content
      </a>
      <ScrollProgress />
      <ObsidianGrid fixed />
      <Navbar />
      <main id="landing-main" className="relative z-10">
        <Hero />
        <ManifestoBand />
        <EcosystemStrip />
        <EngineFlow />
        <HowItWorks />
        <BentoHub />
        <SectionReveal>
          <PresetMarquee />
        </SectionReveal>
        <SectionReveal>
          <AuthorityCounter />
        </SectionReveal>
        <SectionReveal>
          <PowerOfPrecision />
        </SectionReveal>
        <SectionReveal>
          <CapabilitiesBento />
        </SectionReveal>
        <SectionReveal>
          <FaqSection />
        </SectionReveal>
      </main>
      <SiteFooter />
    </div>
  );
}
