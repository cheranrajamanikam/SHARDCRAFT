import type { ReactNode } from 'react';
import { describe, expect, it } from 'vitest';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { Navbar } from './Navbar';
import Hero, { HeroEditorial } from './Hero';
import { HeroStatCards, HERO_FROM_METRICS, HERO_TO_METRICS } from './HeroStatCards';
import { ManifestoBand } from './Manifesto';

function renderWithRouter(ui: ReactNode) {
  return render(<MemoryRouter initialEntries={['/']}>{ui}</MemoryRouter>);
}

describe('landing navbar', () => {
  it('renders brand, editorial links, GitHub and Studio CTA', () => {
    renderWithRouter(<Navbar />);
    const nav = screen.getByRole('navigation', { name: 'Primary' });
    expect(within(nav).getByLabelText('SHARDCRAFT home')).toHaveAttribute('href', '/');
    expect(within(nav).getByRole('link', { name: 'Compiler' })).toHaveAttribute('href', '#compiler');
    expect(within(nav).getByRole('link', { name: 'Topologies' })).toHaveAttribute('href', '#topologies');
    expect(within(nav).getByRole('link', { name: 'Collectives' })).toHaveAttribute('href', '#collectives');
    expect(within(nav).getByRole('link', { name: 'Studio' }).getAttribute('href')).toContain('/studio');
    expect(within(nav).getByLabelText('SHARDCRAFT on GitHub')).toHaveAttribute(
      'href',
      'https://github.com/cheranrajamanikam/SHARDCRAFT',
    );
    const cta = within(nav).getByRole('link', { name: /Launch Studio/ });
    expect(cta.getAttribute('href')).toContain('/studio');
  });

  it('supports a custom studio target', () => {
    renderWithRouter(<Navbar studioTarget="/studio?preset=deepseek-moe" />);
    const cta = screen.getByRole('link', { name: /Launch Studio/ });
    expect(cta).toHaveAttribute('href', '/studio?preset=deepseek-moe');
  });

  it('toggles the mobile menu and closes it with Escape', () => {
    renderWithRouter(<Navbar />);
    const toggle = screen.getByRole('button', { name: 'Open navigation menu' });
    expect(toggle).toHaveAttribute('aria-expanded', 'false');
    fireEvent.click(toggle);
    const close = screen.getByRole('button', { name: 'Close navigation menu' });
    expect(close).toHaveAttribute('aria-expanded', 'true');
    const sheetLinks = screen.getAllByRole('link', { name: 'Compiler' });
    expect(sheetLinks.length).toBeGreaterThanOrEqual(2);
    fireEvent.keyDown(window, { key: 'Escape' });
    expect(screen.getByRole('button', { name: 'Open navigation menu' })).toHaveAttribute(
      'aria-expanded',
      'false',
    );
  });

  it('adds the scrolled treatment after window scroll', () => {
    renderWithRouter(<Navbar />);
    const header = screen.getByRole('banner');
    expect(header.className).toContain('bg-[#050507]/45');
    window.scrollY = 80;
    fireEvent.scroll(window);
    expect(header.className).toContain('bg-[#050507]/82');
  });
});

describe('hero editorial and 3D From/To stat cards', () => {
  it('renders the headline, CTA targets, and hard-number stats', () => {
    renderWithRouter(<HeroEditorial />);
    expect(screen.getByRole('heading', { level: 1 })).toHaveTextContent('68% Cluster MFU');
    expect(screen.getByText('AUTO SHARDING')).toBeInTheDocument();
    expect(screen.getByText('12')).toBeInTheDocument();
    expect(screen.getByText('Workload presets')).toBeInTheDocument();
    expect(screen.getByText('7')).toBeInTheDocument();
    expect(screen.getByText('8')).toBeInTheDocument();
    expect(screen.getByText('0 ms')).toBeInTheDocument();
    const launch = screen.getByRole('link', { name: /Launch 3D Studio/ });
    const trace = screen.getByRole('link', { name: /Inspect Live Trace/ });
    expect(launch.getAttribute('href')).toContain('/studio');
    expect(trace.getAttribute('href')).toContain('/studio');
    expect(trace.getAttribute('href')).toContain('view=gantt');
    expect(screen.getByText(/sdy\.mesh/)).toBeInTheDocument();
  });

  it('renders both full Hero columns and the From/To metric cards', () => {
    renderWithRouter(<Hero />);
    expect(screen.getByTestId('hero-stat-cards')).toBeInTheDocument();
    expect(screen.getByText('From this')).toBeInTheDocument();
    expect(screen.getByText('To this')).toBeInTheDocument();
    expect(screen.getByText('Naive · unsharded')).toBeInTheDocument();
    expect(screen.getByText('Auto-sharded')).toBeInTheDocument();
    expect(screen.getAllByText('Cluster MFU')).toHaveLength(2);
    expect(screen.getByText(HERO_FROM_METRICS.mfu.replace('%', ''))).toBeInTheDocument();
    expect(screen.getByText(HERO_TO_METRICS.mfu.replace('%', ''))).toBeInTheDocument();
    expect(screen.getByText(HERO_FROM_METRICS.commBubble)).toBeInTheDocument();
    expect(screen.getByText(HERO_TO_METRICS.commBubble)).toBeInTheDocument();
    expect(screen.getByText(HERO_FROM_METRICS.step)).toBeInTheDocument();
    expect(screen.getByText(HERO_TO_METRICS.step)).toBeInTheDocument();
  });

  it('handles pointer tracking and pointer leave without crashing', () => {
    render(<HeroStatCards />);
    const root = screen.getByTestId('hero-stat-cards');
    const tiltCards = root.querySelectorAll('.sc-tilt-card');
    expect(tiltCards.length).toBe(2);
    for (const card of Array.from(tiltCards)) {
      fireEvent.pointerMove(card, { clientX: 40, clientY: 30, pointerType: 'mouse' });
      fireEvent.pointerEnter(card, { clientX: 40, clientY: 30, pointerType: 'mouse' });
      fireEvent.pointerLeave(card);
    }
    expect(root).toBeInTheDocument();
  });
});

describe('manifesto band', () => {
  it('renders the manifesto quote and opens the live preview dialog', async () => {
    renderWithRouter(<ManifestoBand />);
    const section = screen.getByRole('region', { name: /Sharding is not guesswork/ });
    expect(section).toHaveAttribute('id', 'manifesto');
    expect(document.getElementById('manifesto-quote')?.tagName).toBe('BLOCKQUOTE');
    expect(screen.getByText(/Sharding is not guesswork/)).toBeInTheDocument();
    expect(screen.getByText('Every. Single. Collective.')).toBeInTheDocument();
    expect(screen.getByText('The SHARDCRAFT Manifesto')).toBeInTheDocument();

    const trigger = screen.getByRole('button', { name: /Open Live 72-GPU Mesh/i });
    expect(trigger).toHaveAttribute('aria-haspopup', 'dialog');
    expect(trigger).toHaveAttribute('aria-expanded', 'false');
    fireEvent.click(trigger);

    const dialog = screen.getByRole('dialog');
    expect(dialog).toHaveAttribute('aria-modal', 'true');
    expect(screen.getByText('Live browser preview')).toBeInTheDocument();
    expect(screen.getByText('Synthesized collectives')).toBeInTheDocument();
    expect(screen.getByRole('link', { name: /Open Live 72-GPU Mesh/ })).toHaveAttribute(
      'href',
      expect.stringContaining('/studio'),
    );
    expect(screen.getByRole('link', { name: 'Inspect Shardy IR' }).getAttribute('href')).toContain(
      'view=shardy',
    );

    fireEvent.click(within(dialog).getByRole('button', { name: 'Close live preview' }));
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument());
  });

  it('closes the live preview dialog with Escape', async () => {
    renderWithRouter(<ManifestoBand presetId="deepseek-moe" topology="ironwood" algorithm="nvls" />);
    const trigger = screen.getByRole('button', { name: /Open Live 72-GPU Mesh/i });
    fireEvent.click(trigger);
    expect(screen.getByRole('dialog')).toBeInTheDocument();
    expect(trigger).toHaveAttribute('aria-expanded', 'true');
    fireEvent.keyDown(document, { key: 'Escape' });
    expect(trigger).toHaveAttribute('aria-expanded', 'false');
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument());
  });
});
