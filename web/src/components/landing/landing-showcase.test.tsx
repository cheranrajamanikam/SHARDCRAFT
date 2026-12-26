import type { ReactNode } from 'react';
import { describe, expect, it } from 'vitest';
import { fireEvent, render, screen, within } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { HowItWorks, JOURNEY_STEPS } from './HowItWorks';
import { PresetMarquee } from './PresetMarquee';
import { FAQ_ITEMS, FaqSection } from './FaqSection';
import { PRESETS } from '../../offline';

function renderWithRouter(ui: ReactNode) {
  return render(<MemoryRouter initialEntries={['/']}>{ui}</MemoryRouter>);
}

describe('How it works carousel', () => {
  it('renders three journey cards with deep links into Studio views', () => {
    const { container } = renderWithRouter(<HowItWorks />);
    expect(JOURNEY_STEPS).toHaveLength(3);
    expect(screen.getByRole('heading', { name: /From MLIR to MFU/ })).toBeInTheDocument();

    const carousel = screen.getByRole('region', { name: 'SHARDCRAFT three-step workflow' });
    expect(carousel).toHaveAttribute('aria-roledescription', 'carousel');

    for (const step of JOURNEY_STEPS) {
      const card = screen.getByRole('article', { name: `Step ${step.number}: ${step.title}` });
      expect(card).toBeInTheDocument();
      expect(within(card).getByText(step.kicker)).toBeInTheDocument();
      expect(within(card).getByText(step.body)).toBeInTheDocument();
      for (const tag of step.tags) {
        expect(within(card).getByText(tag)).toBeInTheDocument();
      }
      const link = within(card).getByRole('link', { name: /Try in Studio/ });
      expect(link.getAttribute('href')).toContain('/studio');
      expect(link.getAttribute('href')).toContain(`preset=${step.studioQuery.preset}`);
      expect(link.getAttribute('href')).toContain(`view=${step.studioQuery.view}`);
    }

    expect(container.querySelectorAll('[data-preview-slot]')).toHaveLength(3);
  });

  it('uses custom preview renderers when provided', () => {
    renderWithRouter(
      <HowItWorks renderPreview={(step) => <div data-testid="custom-preview">preview-{step.number}</div>} />,
    );
    expect(screen.getAllByTestId('custom-preview')).toHaveLength(3);
    expect(screen.getByText('preview-01')).toBeInTheDocument();
    expect(screen.getByText('preview-02')).toBeInTheDocument();
    expect(screen.getByText('preview-03')).toBeInTheDocument();
  });

  it('steps forward, backward, and jumps with indicators', () => {
    renderWithRouter(<HowItWorks />);
    const prev = screen.getByRole('button', { name: 'Previous step' });
    const next = screen.getByRole('button', { name: 'Next step' });
    const dots = JOURNEY_STEPS.map((step) =>
      screen.getByRole('button', { name: `Go to step ${step.number}: ${step.title}` }),
    );

    expect(prev).toBeDisabled();
    expect(next).toBeEnabled();
    expect(dots[0]).toHaveAttribute('aria-current', 'true');
    expect(dots[1]).toHaveAttribute('aria-current', 'false');
    expect(
      screen.getByText(
        (_content, element) =>
          element?.tagName === 'DIV' &&
          element.className.includes('mr-1') &&
          element.textContent?.replace(/\s+/g, ' ').trim() === '01 / 03',
      ),
    ).toBeInTheDocument();

    fireEvent.click(next);
    expect(dots[1]).toHaveAttribute('aria-current', 'true');
    expect(dots[0]).toHaveAttribute('aria-current', 'false');
    expect(prev).toBeEnabled();

    fireEvent.click(next);
    expect(dots[2]).toHaveAttribute('aria-current', 'true');
    expect(next).toBeDisabled();

    fireEvent.click(prev);
    expect(dots[1]).toHaveAttribute('aria-current', 'true');
    expect(next).toBeEnabled();

    fireEvent.click(dots[2]);
    expect(dots[2]).toHaveAttribute('aria-current', 'true');
    fireEvent.click(dots[0]);
    expect(dots[0]).toHaveAttribute('aria-current', 'true');
    expect(prev).toBeDisabled();
  });
});

describe('12-workload preset marquee', () => {
  it('renders every preset twice for seamless loops, with accessible links', () => {
    const { container } = renderWithRouter(<PresetMarquee />);
    expect(PRESETS).toHaveLength(12);
    expect(screen.getByRole('heading', { name: /Twelve frontier workloads/ })).toBeInTheDocument();
    expect(container.querySelector('#topologies')).toBeInTheDocument();

    const cards = Array.from(container.querySelectorAll<HTMLAnchorElement>('[data-preset-id]'));
    expect(cards).toHaveLength(24);
    const uniqueIds = new Set(cards.map((card) => card.dataset.presetId));
    expect(uniqueIds.size).toBe(12);
    for (const preset of PRESETS) {
      expect(uniqueIds.has(preset.id)).toBe(true);
    }

    const accessibleCards = cards.filter((card) => !card.closest('[aria-hidden="true"]'));
    expect(accessibleCards).toHaveLength(12);
    for (const card of accessibleCards) {
      const id = card.dataset.presetId ?? '';
      const preset = PRESETS.find((p) => p.id === id);
      expect(preset).toBeTruthy();
      expect(card).toHaveAttribute('aria-label', `Open ${preset!.name} in Studio`);
      const href = card.getAttribute('href') ?? '';
      expect(href).toContain(`preset=${preset!.id}`);
      expect(href).toContain(`topology=${preset!.topology}`);
      expect(href).toContain(`algorithm=${preset!.algorithm}`);
      expect(within(card).getByRole('heading', { level: 3 })).toHaveTextContent(preset!.shortName);
      expect(card.textContent).toMatch(/% MFU/);
    }

    const directions = Array.from(container.querySelectorAll<HTMLElement>('[data-marquee-direction]')).map(
      (el) => el.dataset.marqueeDirection,
    );
    expect(directions).toEqual(['left', 'right']);
    expect(screen.getByText('12 presets')).toBeInTheDocument();
    expect(screen.getByText('7 topologies')).toBeInTheDocument();
    expect(screen.getByText('8 collective algos')).toBeInTheDocument();
  });
});

describe('FAQ accordion', () => {
  it('renders all questions with the first answer expanded and toggles others', () => {
    const { container } = renderWithRouter(<FaqSection />);
    expect(FAQ_ITEMS).toHaveLength(7);
    expect(container.querySelector('#faq')).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: /Everything.*about to ask/ })).toBeInTheDocument();

    const buttons = FAQ_ITEMS.map((_, index) => container.querySelector<HTMLButtonElement>(`#faq-button-${index}`));
    expect(buttons.every(Boolean)).toBe(true);
    expect(buttons[0]).toHaveAttribute('aria-expanded', 'true');
    expect(buttons[1]).toHaveAttribute('aria-expanded', 'false');
    expect(screen.getByText(FAQ_ITEMS[0].answer)).toBeInTheDocument();
    expect(screen.queryByText(FAQ_ITEMS[1].answer)).not.toBeInTheDocument();

    fireEvent.click(buttons[1]!);
    expect(buttons[1]).toHaveAttribute('aria-expanded', 'true');
    expect(buttons[0]).toHaveAttribute('aria-expanded', 'false');
    expect(screen.getByText(FAQ_ITEMS[1].answer)).toBeInTheDocument();
    expect(container.querySelector('#faq-panel-1')).toBeInTheDocument();

    fireEvent.click(buttons[1]!);
    expect(buttons[1]).toHaveAttribute('aria-expanded', 'false');
    expect(buttons[0]).toHaveAttribute('aria-expanded', 'false');

    fireEvent.click(buttons[6]!);
    expect(buttons[6]).toHaveAttribute('aria-expanded', 'true');
    expect(screen.getByText(FAQ_ITEMS[6].answer)).toBeInTheDocument();
    expect(buttons[0]).toHaveAttribute('aria-expanded', 'false');
  });

  it('links to the GitHub repository and Studio', () => {
    renderWithRouter(<FaqSection />);
    const repo = screen.getByRole('link', { name: /Open GitHub repository/ });
    expect(repo).toHaveAttribute('href', 'https://github.com/cheranrajamanikam/SHARDCRAFT');
    const skip = screen.getByRole('link', { name: /Skip ahead to Studio/ });
    expect(skip.getAttribute('href')).toContain('/studio');
  });
});
