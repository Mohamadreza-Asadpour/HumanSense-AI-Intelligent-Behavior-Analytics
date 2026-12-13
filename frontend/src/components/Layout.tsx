import { useEffect, useState } from 'react';
import { NavLink, Outlet, useLocation } from 'react-router-dom';
import { get } from '../api/client';
import type { HealthStatus } from '../api/types';
import { usePolling } from '../hooks/usePolling';
import type { PollingResult } from '../hooks/usePolling';
import {
  IconActivity,
  IconCamera,
  IconCrowd,
  IconDashboard,
  IconEvents,
  IconLive,
  IconMenu,
  IconSystem,
  IconX,
} from './icons';
import type { IconProps } from './icons';
import type { ReactNode } from 'react';

interface NavItem {
  to: string;
  label: string;
  icon: (props: IconProps) => ReactNode;
  end?: boolean;
}

const NAV_ITEMS: NavItem[] = [
  { to: '/', label: 'Dashboard', icon: IconDashboard, end: true },
  { to: '/live', label: 'Live Monitoring', icon: IconLive },
  { to: '/activity', label: 'Activity Analytics', icon: IconActivity },
  { to: '/crowd', label: 'Crowd Analytics', icon: IconCrowd },
  { to: '/events', label: 'Events', icon: IconEvents },
  { to: '/cameras', label: 'Camera Management', icon: IconCamera },
  { to: '/system', label: 'System Performance', icon: IconSystem },
];

function BrandMark() {
  return (
    <span className="flex h-9 w-9 items-center justify-center rounded-lg bg-accent/15 text-accent">
      <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
        <circle cx="12" cy="12" r="3.5" />
        <path d="M12 2.5c5.3 0 9.5 4.3 9.5 9.5S17.3 21.5 12 21.5 2.5 17.3 2.5 12" />
        <path d="M2.5 12c0-2 4.3-2 4.3-4.5" />
      </svg>
    </span>
  );
}

function Brand() {
  return (
    <div className="flex items-center gap-3">
      <BrandMark />
      <div>
        <p className="text-sm font-semibold leading-tight text-ink">HumanSense AI</p>
        <p className="text-[11px] leading-tight text-ink-faint">Video Analytics</p>
      </div>
    </div>
  );
}

function HealthChip({ health }: { health: PollingResult<HealthStatus> }) {
  if (health.data) {
    return (
      <span
        className="inline-flex items-center gap-2 rounded-full border border-emerald-500/40 bg-emerald-500/10 px-3 py-1 text-xs font-medium text-emerald-300"
        title={`status: ${health.data.status} · environment: ${health.data.environment}`}
      >
        <span className="relative flex h-2 w-2">
          <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-emerald-400 opacity-50" />
          <span className="relative inline-flex h-2 w-2 rounded-full bg-emerald-400" />
        </span>
        API online{health.data.version ? ` · v${health.data.version}` : ''}
      </span>
    );
  }
  if (health.error) {
    return (
      <span
        className="inline-flex items-center gap-2 rounded-full border border-red-500/40 bg-red-500/10 px-3 py-1 text-xs font-medium text-red-300"
        title={health.error.message}
      >
        <span className="h-2 w-2 rounded-full bg-red-400" />
        API offline
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-2 rounded-full border border-edge bg-panel px-3 py-1 text-xs font-medium text-ink-dim">
      <span className="h-2 w-2 animate-pulse rounded-full bg-ink-faint" />
      API checking…
    </span>
  );
}

function SidebarNav() {
  return (
    <nav className="flex-1 space-y-1 overflow-y-auto p-3">
      {NAV_ITEMS.map((item) => (
        <NavLink
          key={item.to}
          to={item.to}
          end={item.end}
          className={({ isActive }) =>
            `flex items-center gap-3 rounded-lg px-3 py-2 text-sm transition-colors duration-150 ${
              isActive
                ? 'bg-panel-hover font-medium text-accent'
                : 'text-ink-dim hover:bg-panel-hover hover:text-ink'
            }`
          }
        >
          <item.icon size={17} />
          {item.label}
        </NavLink>
      ))}
    </nav>
  );
}

export function Layout() {
  const [menuOpen, setMenuOpen] = useState(false);
  const location = useLocation();
  const health = usePolling<HealthStatus>(() => get<HealthStatus>('/health'), 15_000);

  useEffect(() => {
    setMenuOpen(false);
  }, [location.pathname]);

  return (
    <div className="min-h-screen bg-canvas text-ink">
      {menuOpen && (
        <div
          className="fixed inset-0 z-40 bg-black/60 lg:hidden"
          onClick={() => setMenuOpen(false)}
          aria-hidden="true"
        />
      )}

      <aside
        className={`fixed inset-y-0 left-0 z-50 flex w-64 flex-col border-r border-edge bg-panel transition-transform duration-200 lg:translate-x-0 ${
          menuOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        <div className="flex items-center justify-between border-b border-edge px-4 py-4">
          <Brand />
          <button
            type="button"
            className="rounded-lg p-1.5 text-ink-dim hover:bg-panel-hover hover:text-ink lg:hidden"
            onClick={() => setMenuOpen(false)}
            aria-label="Close navigation"
          >
            <IconX size={18} />
          </button>
        </div>
        <SidebarNav />
        <div className="border-t border-edge p-3">
          <HealthChip health={health} />
        </div>
      </aside>

      <div className="flex min-h-screen flex-col lg:pl-64">
        <header className="sticky top-0 z-30 flex h-14 items-center justify-between gap-3 border-b border-edge bg-canvas/90 px-4 backdrop-blur lg:px-8">
          <div className="flex items-center gap-3">
            <button
              type="button"
              className="rounded-lg p-1.5 text-ink-dim hover:bg-panel-hover hover:text-ink lg:hidden"
              onClick={() => setMenuOpen(true)}
              aria-label="Open navigation"
            >
              <IconMenu size={20} />
            </button>
            <div className="lg:hidden">
              <Brand />
            </div>
          </div>
          <div className="hidden lg:block">
            <HealthChip health={health} />
          </div>
        </header>

        <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 lg:px-8">
          <Outlet />
        </main>

        <footer className="border-t border-edge px-4 py-3 text-center text-[11px] text-ink-faint lg:px-8">
          HumanSense AI dashboard — computer-vision video analytics
        </footer>
      </div>
    </div>
  );
}
