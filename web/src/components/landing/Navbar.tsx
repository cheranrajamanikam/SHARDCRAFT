import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { ArrowUpRight, Github, Menu, X } from 'lucide-react';
import { AnimatePresence, motion } from 'framer-motion';
import { DottedMatrixEmblem, ShardcraftMark } from '../brand/Logo';
import { GITHUB_URL, defaultStudioHref } from '../../lib/routes';

const CENTER_LINKS = [
  { label: 'Compiler', href: '#compiler' },
  { label: 'Topologies', href: '#topologies' },
  { label: 'Collectives', href: '#collectives' },
  { label: 'Studio', href: defaultStudioHref() },
] as const;

export interface NavbarProps {
  /** Optional override for the Studio CTA target. */
  studioTarget?: string;
}

/**
 * Sticky matte navbar (Reference 1 rhythm, Reference 2 emblem): dotted-matrix
 * mesh mark, SHARD/CRAFT wordmark, editorial center links, GitHub link, and a
 * glassmorphic pill CTA with a circular crimson arrow badge.
 */
export function Navbar({ studioTarget = defaultStudioHref() }: NavbarProps) {
  const [scrolled, setScrolled] = useState(false);
  const [open, setOpen] = useState(false);

  useEffect(() => {
    if (typeof window === 'undefined') return;
    const onScroll = () => setScrolled(window.scrollY > 14);
    onScroll();
    window.addEventListener('scroll', onScroll, { passive: true });
    return () => window.removeEventListener('scroll', onScroll);
  }, []);

  useEffect(() => {
    if (!open) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setOpen(false);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open]);

  return (
    <header
      className={[
        'fixed inset-x-0 top-0 z-50 transition-all duration-500',
        scrolled
          ? 'border-b border-white/[0.08] bg-[#050507]/82 shadow-[0_18px_50px_-30px_rgba(0,0,0,0.95)] backdrop-blur-2xl backdrop-saturate-150'
          : 'border-b border-transparent bg-[#050507]/45 backdrop-blur-xl',
      ].join(' ')}
    >
      <nav
        className="mx-auto flex h-[68px] max-w-[1320px] items-center justify-between gap-6 px-5 sm:px-8"
        aria-label="Primary"
      >
        {/* Left: emblem + wordmark */}
        <Link
          to="/"
          className="group flex items-center gap-2.5 rounded-xl outline-none"
          aria-label="SHARDCRAFT home"
          onClick={() => setOpen(false)}
        >
          <DottedMatrixEmblem size={32} className="transition-transform duration-500 group-hover:rotate-[8deg]" />
          <ShardcraftMark />
        </Link>

        {/* Center: editorial links */}
        <ul className="hidden items-center gap-1 lg:flex">
          {CENTER_LINKS.map((item) => {
            const isRoute = item.href.startsWith('/');
            const cls =
              'relative rounded-full px-4 py-2 text-[13.5px] font-medium text-white/62 transition-colors duration-300 hover:text-white';
            return (
              <li key={item.label}>
                {isRoute ? (
                  <Link to={item.href} className={cls}>
                    {item.label}
                  </Link>
                ) : (
                  <a href={item.href} className={cls}>
                    {item.label}
                  </a>
                )}
              </li>
            );
          })}
        </ul>

        {/* Right: GitHub + CTA */}
        <div className="flex items-center gap-2.5 sm:gap-3">
          <a
            href={GITHUB_URL}
            target="_blank"
            rel="noreferrer noopener"
            className="hidden items-center gap-2 rounded-full px-3 py-2 text-[13px] font-medium text-white/60 transition-colors hover:text-white sm:inline-flex"
            aria-label="SHARDCRAFT on GitHub"
          >
            <Github size={16} strokeWidth={1.8} />
            <span>GitHub</span>
          </a>

          <Link
            to={studioTarget}
            className="group relative inline-flex items-center gap-2.5 rounded-full border border-white/[0.12] bg-white/[0.055] py-1.5 pl-4 pr-1.5 text-[13px] font-semibold text-white shadow-[0_12px_32px_-18px_rgba(255,15,91,0.65)] backdrop-blur-xl transition-all duration-300 hover:border-[#FF2E74]/45 hover:bg-white/[0.09]"
          >
            <span className="whitespace-nowrap">Launch Studio</span>
            <span className="grid size-7 place-items-center rounded-full bg-[#FF0F5B] text-white shadow-[0_0_20px_-2px_rgba(255,15,91,0.8)] transition-transform duration-300 group-hover:rotate-45">
              <ArrowUpRight size={14} strokeWidth={2.4} />
            </span>
          </Link>

          <button
            type="button"
            onClick={() => setOpen((v) => !v)}
            className="grid size-9 place-items-center rounded-full border border-white/10 bg-white/[0.04] text-white/80 transition-colors hover:text-white lg:hidden"
            aria-label={open ? 'Close navigation menu' : 'Open navigation menu'}
            aria-expanded={open}
          >
            {open ? <X size={17} /> : <Menu size={17} />}
          </button>
        </div>
      </nav>

      {/* Mobile sheet */}
      <AnimatePresence>
        {open ? (
          <motion.div
            initial={{ opacity: 0, height: 0 }}
            animate={{ opacity: 1, height: 'auto' }}
            exit={{ opacity: 0, height: 0 }}
            transition={{ duration: 0.28, ease: [0.16, 1, 0.3, 1] }}
            className="overflow-hidden border-b border-white/[0.08] bg-[#07080b]/95 backdrop-blur-2xl lg:hidden"
          >
            <ul className="mx-auto flex max-w-[1320px] flex-col gap-1 px-5 py-4 sm:px-8">
              {CENTER_LINKS.map((item) => (
                <li key={item.label}>
                  {item.href.startsWith('/') ? (
                    <Link
                      to={item.href}
                      onClick={() => setOpen(false)}
                      className="block rounded-xl px-3 py-2.5 text-[15px] font-medium text-white/80 hover:bg-white/[0.05] hover:text-white"
                    >
                      {item.label}
                    </Link>
                  ) : (
                    <a
                      href={item.href}
                      onClick={() => setOpen(false)}
                      className="block rounded-xl px-3 py-2.5 text-[15px] font-medium text-white/80 hover:bg-white/[0.05] hover:text-white"
                    >
                      {item.label}
                    </a>
                  )}
                </li>
              ))}
              <li className="mt-1 border-t border-white/[0.06] pt-2">
                <a
                  href={GITHUB_URL}
                  target="_blank"
                  rel="noreferrer noopener"
                  className="flex items-center gap-2 rounded-xl px-3 py-2.5 text-[15px] font-medium text-white/70 hover:bg-white/[0.05] hover:text-white"
                >
                  <Github size={16} /> GitHub
                </a>
              </li>
            </ul>
          </motion.div>
        ) : null}
      </AnimatePresence>
    </header>
  );
}

export default Navbar;
