import { useState } from 'react';
import { Link } from 'react-router-dom';
import { AnimatePresence, motion } from 'framer-motion';
import { ArrowUpRight, Github, Plus } from 'lucide-react';
import { GITHUB_URL, studioHref } from '../../lib/routes';

interface FaqItem {
  question: string;
  answer: string;
  tag: string;
}

export const FAQ_ITEMS: FaqItem[] = [
  {
    question: 'Do I need a GPU cluster or a running server to use SHARDCRAFT?',
    tag: 'Getting started',
    answer:
      'No. The landing page and Studio ship with a deterministic browser engine that mirrors the Go simulation core: Shardy propagation, collective synthesis, link telemetry, Gantt overlap, chaos injection, and Pareto sweeps all run locally in milliseconds. If the Go API is reachable, the client automatically upgrades to live telemetry; if not, it falls back seamlessly and tells you which engine produced the result.',
  },
  {
    question: 'How can a browser simulation be deterministic and cycle-exact?',
    tag: 'Engine',
    answer:
      'Every run is driven by an explicit cost model rather than random sampling. Your StableHLO-style op graph and sdy.mesh resolve through priority-ordered Shardy rounds. Collectives are lowered onto the selected fabric graph, each link is weighted by bandwidth, latency, and contention, and compute and communication streams are scheduled against the same step clock. Given the same preset, mesh, and fault configuration, you get identical MFU, step time, bubbles, and packet frames every time.',
  },
  {
    question: 'Where does the 68% Cluster MFU number come from?',
    tag: 'Metrics',
    answer:
      'MFU is derived from useful model FLOPs divided by peak cluster throughput over the scheduled step time. The cockpit breaks it into compute utilization, communication overlap, and link headroom, and shows a before/after comparison against naive SPMD. Start from the Llama-405B NVL72 preset and disable a mesh axis to watch the number move live.',
  },
  {
    question: 'Does it model MoE All-to-All and expert skew?',
    tag: 'MoE',
    answer:
      'Yes. DeepSeek-V3 MoE and the Hot-Expert Skew preset synthesize pairwise or hierarchical All-to-All dispatch and combine collectives. Skew routing with Zipf hot experts to create cascading stragglers, then watch crimson congestion halos and pipeline bubbles spread through the mesh. The Chaos drawer exposes the same controls live in Studio.',
  },
  {
    question: 'Which topologies and collective algorithms are supported?',
    tag: 'Fabric',
    answer:
      'Seven topologies ship in the box: GB300 NVL72, Ironwood 64/128/256 3D torus, 2D torus, Dragonfly, and Fat-Tree. Algorithms include Auto, Ring, Halving-Doubling, Double Binary Tree, NVLS, PAT, pairwise All-to-All, and hierarchical All-to-All. Illegal algorithm/collective combinations are filtered automatically, and PAT/NVLS routing respects the physical rail structure.',
  },
  {
    question: 'Can I export traces into my existing performance workflow?',
    tag: 'Exports',
    answer:
      'Every simulation produces a Perfetto-compatible JSON trace and a Markdown scorecard. Download them from the Studio export panel or hit the Go API endpoints directly. The trace includes compute slices, collective events, exposed windows, and pipeline bubbles timestamped in milliseconds so you can open it beside real hardware captures.',
  },
  {
    question: 'How do the Go server and React Studio relate?',
    tag: 'Architecture',
    answer:
      'The Go module is both a CLI and a REST + WebSocket server: compile, simulate, sweep, chaos, trace, bench, and serve. The React 19 + Three.js frontend consumes those endpoints when available and can also run standalone as a static site. OpenAPI-style JSON contracts are shared, and the /ws/sim socket streams live compile progress and simulation events for multi-client sessions.',
  },
];

/**
 * Gallery-white FAQ accordion. Questions expand with spring-physics height
 * transitions, rotating plus/cross icons, and accessible aria-expanded
 * controls. Anchored by a small editorial rail on the left.
 */
export function FaqSection() {
  const [openIndex, setOpenIndex] = useState<number | null>(0);

  return (
    <section
      id="faq"
      className="relative isolate overflow-hidden border-b border-[#E2E6EE] bg-white py-24 text-[#09090C] sm:py-32"
      aria-labelledby="faq-title"
    >
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 opacity-70 [background-image:linear-gradient(to_right,#EFF1F5_1px,transparent_1px),linear-gradient(to_bottom,#EFF1F5_1px,transparent_1px)] [background-size:64px_64px] [mask-image:radial-gradient(ellipse_at_top_left,black,transparent_72%)]"
      />

      <div className="relative mx-auto max-w-[1320px] px-5 sm:px-8">
        <div className="grid gap-12 lg:grid-cols-12 lg:gap-10">
          {/* Left sticky intro */}
          <div className="lg:col-span-4">
            <div className="lg:sticky lg:top-28">
              <div className="inline-flex items-center gap-2 rounded-full border border-[#E2E6EE] bg-white px-3.5 py-1.5">
                <span className="size-1.5 rounded-full bg-[#FF0F5B]" />
                <span className="sc-mono-caps text-[#3F4450]">Questions, answered</span>
              </div>
              <h2 id="faq-title" className="sc-display mt-5 text-[clamp(2.4rem,4.6vw,4.1rem)] font-extrabold leading-[0.94] tracking-[-0.052em] text-[#09090C]">
                Everything
                <br />
                you were
                <br />
                <span className="text-[#FF0F5B]">about to ask.</span>
              </h2>
              <p className="sc-prose mt-5 max-w-[360px] text-[14.5px] leading-relaxed text-[#3F4450]">
                No hand-waving. Here is exactly how the compiler, cost model, and offline fallback
                fit together.
              </p>

              <div className="mt-8 rounded-[1.5rem] border border-[#E2E6EE] bg-white p-5 shadow-[0_24px_60px_-40px_rgba(9,9,12,0.35)]">
                <div className="flex items-center gap-2.5">
                  <span className="grid size-9 place-items-center rounded-xl bg-[#09090C] text-white">
                    <Github size={16} strokeWidth={1.9} />
                  </span>
                  <div>
                    <div className="text-[13px] font-semibold text-[#09090C]">Read the source</div>
                    <div className="text-[11px] text-[#6B7280]">Go core, CLI, OpenAPI docs, and Studio</div>
                  </div>
                </div>
                <div className="mt-4 flex flex-col gap-2">
                  <a
                    href={GITHUB_URL}
                    target="_blank"
                    rel="noreferrer noopener"
                    className="group inline-flex items-center justify-between rounded-full bg-[#09090C] px-4 py-2.5 text-[12.5px] font-semibold text-white transition-colors hover:bg-[#FF0F5B]"
                  >
                    Open GitHub repository
                    <ArrowUpRight size={14} strokeWidth={2.3} className="transition-transform group-hover:translate-x-0.5 group-hover:-translate-y-0.5" />
                  </a>
                  <Link
                    to={studioHref({ preset: 'llama-405b', topology: 'nvl72' })}
                    className="inline-flex items-center justify-between rounded-full border border-[#E2E6EE] px-4 py-2.5 text-[12.5px] font-semibold text-[#3F4450] transition-colors hover:border-[#09090C] hover:text-[#09090C]"
                  >
                    Skip ahead to Studio
                    <ArrowUpRight size={14} strokeWidth={2.3} />
                  </Link>
                </div>
              </div>
            </div>
          </div>

          {/* Accordion */}
          <div className="lg:col-span-8">
            <div className="divide-y divide-[#E2E6EE] border-y border-[#E2E6EE]">
              {FAQ_ITEMS.map((item, index) => {
                const open = openIndex === index;
                const panelId = `faq-panel-${index}`;
                const buttonId = `faq-button-${index}`;
                return (
                  <div key={item.question} className="group">
                    <h3>
                      <button
                        id={buttonId}
                        type="button"
                        aria-expanded={open}
                        aria-controls={panelId}
                        onClick={() => setOpenIndex(open ? null : index)}
                        className="flex w-full items-start justify-between gap-5 py-6 text-left outline-none focus-visible:ring-2 focus-visible:ring-[#FF0F5B]/40 sm:py-7"
                      >
                        <span className="flex min-w-0 items-start gap-4 sm:gap-6">
                          <span className="sc-mono mt-1 hidden w-6 shrink-0 text-[11px] text-[#9AA2B1] sm:block">
                            {String(index + 1).padStart(2, '0')}
                          </span>
                          <span>
                            <span className="sc-mono-caps block text-[9px] text-[#FF0F5B]">{item.tag}</span>
                            <span className={[
                              'sc-display mt-1.5 block text-[clamp(1.05rem,1.65vw,1.38rem)] font-bold leading-[1.2] tracking-[-0.03em] transition-colors duration-300',
                              open ? 'text-[#09090C]' : 'text-[#09090C]/78 group-hover:text-[#09090C]',
                            ].join(' ')}>
                              {item.question}
                            </span>
                          </span>
                        </span>
                        <span
                          className={[
                            'mt-1 grid size-9 shrink-0 place-items-center rounded-full border transition-all duration-300',
                            open
                              ? 'rotate-45 border-[#09090C] bg-[#09090C] text-white'
                              : 'border-[#D7DCE5] bg-white text-[#3F4450] group-hover:border-[#09090C] group-hover:text-[#09090C]',
                          ].join(' ')}
                          aria-hidden="true"
                        >
                          <Plus size={16} strokeWidth={2.2} />
                        </span>
                      </button>
                    </h3>

                    <AnimatePresence initial={false}>
                      {open ? (
                        <motion.div
                          key="content"
                          id={panelId}
                          role="region"
                          aria-labelledby={buttonId}
                          initial={{ height: 0, opacity: 0 }}
                          animate={{ height: 'auto', opacity: 1 }}
                          exit={{ height: 0, opacity: 0 }}
                          transition={{ type: 'spring', stiffness: 320, damping: 34, mass: 0.85 }}
                          className="overflow-hidden"
                        >
                          <div className="pb-7 pl-0 pr-10 sm:pl-[2.5rem]">
                            <p className="sc-prose max-w-[680px] text-[14px] leading-[1.75] text-[#3F4450]">
                              {item.answer}
                            </p>
                          </div>
                        </motion.div>
                      ) : null}
                    </AnimatePresence>
                  </div>
                );
              })}
            </div>

            <p className="sc-mono mt-5 text-[10.5px] text-[#9AA2B1]">
              Still stuck? Open an issue on GitHub — include the preset and mesh so we can reproduce it.
            </p>
          </div>
        </div>
      </div>
    </section>
  );
}

export default FaqSection;
