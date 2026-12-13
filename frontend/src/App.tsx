import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { Layout } from './components/Layout';
import { Dashboard } from './pages/Dashboard';
import { LiveMonitoring } from './pages/LiveMonitoring';
import { ActivityAnalytics } from './pages/ActivityAnalytics';
import { CrowdAnalytics } from './pages/CrowdAnalytics';
import { Events } from './pages/Events';
import { Cameras } from './pages/Cameras';
import { SystemPerformance } from './pages/SystemPerformance';

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<Layout />}>
          <Route path="/" element={<Dashboard />} />
          <Route path="/live" element={<LiveMonitoring />} />
          <Route path="/activity" element={<ActivityAnalytics />} />
          <Route path="/crowd" element={<CrowdAnalytics />} />
          <Route path="/events" element={<Events />} />
          <Route path="/cameras" element={<Cameras />} />
          <Route path="/system" element={<SystemPerformance />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Route>
      </Routes>
    </BrowserRouter>
  );
}
