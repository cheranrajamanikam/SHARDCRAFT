export type CameraPreset = 'isometric' | 'top' | 'rack' | 'reset' | 'orbit';

export type StudioView = 'mesh' | 'shardy' | 'gantt' | 'collectives' | 'chaos' | 'export';

export const STUDIO_VIEW_ORDER: StudioView[] = [
  'mesh',
  'gantt',
  'shardy',
  'collectives',
  'chaos',
  'export',
];

export const STUDIO_VIEW_LABELS: Record<StudioView, string> = {
  mesh: '3D Cluster',
  shardy: 'Shardy IR',
  gantt: 'Overlap Gantt',
  collectives: 'Collectives',
  chaos: 'Chaos Lab',
  export: 'Exports',
};

export function isStudioView(value: string | null | undefined): value is StudioView {
  return value === 'mesh' || value === 'shardy' || value === 'gantt' || value === 'collectives' || value === 'chaos' || value === 'export';
}
