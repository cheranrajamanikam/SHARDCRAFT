export const GITHUB_URL = 'https://github.com/cheranrajamanikam/SHARDCRAFT';

export interface StudioQuery {
  preset?: string;
  topology?: string;
  algorithm?: string;
  chaos?: string;
  view?: 'mesh' | 'shardy' | 'gantt' | 'collectives' | 'chaos' | 'export';
  axis?: string;
}

/** Builds a deep-linkable Studio route with pre-loaded workload parameters. */
export function studioHref(query: StudioQuery = {}): string {
  const params = new URLSearchParams();
  if (query.preset) params.set('preset', query.preset);
  if (query.topology) params.set('topology', query.topology);
  if (query.algorithm) params.set('algorithm', query.algorithm);
  if (query.chaos) params.set('chaos', query.chaos);
  if (query.view) params.set('view', query.view);
  if (query.axis) params.set('axis', query.axis);
  const search = params.toString();
  return search ? `/studio?${search}` : '/studio';
}

export interface LandingNavItem {
  label: string;
  href: string;
  external?: boolean;
}

export const LANDING_NAV_ITEMS: LandingNavItem[] = [
  { label: 'Compiler', href: '#compiler' },
  { label: 'Topologies', href: '#topologies' },
  { label: 'Collectives', href: '#collectives' },
  { label: 'Studio', href: '/studio' },
];
