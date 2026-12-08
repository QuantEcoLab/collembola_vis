import { Routes, Route, Navigate } from 'react-router-dom'
import RequireAuth from './components/auth/RequireAuth'
import LoginPage from './pages/LoginPage'
import WorkspacePage from './pages/WorkspacePage'
import ProjectsPage from './pages/ProjectsPage'
import ProjectDetailPage from './pages/ProjectDetailPage'
import FineTunePage from './pages/FineTunePage'
import DetectorDatasetPage from './pages/DetectorDatasetPage'
import ResultReviewPage from './pages/ResultReviewPage'

export default function App() {
  return (
    <Routes>
      <Route path="/login" element={<LoginPage />} />
      <Route element={<RequireAuth />}>
        <Route path="/" element={<Navigate to="/projects" replace />} />
        <Route path="/projects" element={<ProjectsPage />} />
        <Route path="/projects/:id" element={<ProjectDetailPage />} />
        <Route path="/workspace" element={<WorkspacePage />} />
        <Route path="/results/:jobId" element={<ResultReviewPage />} />
        <Route path="/finetune" element={<FineTunePage />} />
        <Route path="/detector-dataset" element={<DetectorDatasetPage />} />
        <Route path="*" element={<Navigate to="/projects" replace />} />
      </Route>
    </Routes>
  )
}
