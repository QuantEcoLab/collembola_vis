import { fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter, Route, Routes, useLocation } from 'react-router-dom'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import RequireAuth from '../components/auth/RequireAuth'
import LoginPage from './LoginPage'
import { useAuthStore } from '../store/authStore'

function Destination() {
  const location = useLocation()
  return <p>Loaded {location.pathname}{location.search}</p>
}
beforeEach(() => {
  useAuthStore.setState({ token: null, username: null, role: null })
  vi.stubGlobal('fetch', vi.fn().mockResolvedValueOnce({ ok: true, json: async () => ({ access_token: 'token' }) })
    .mockResolvedValueOnce({ ok: true, json: async () => ({ role: 'user', username: 'user1' }) }))
})
describe('Result links through login', () => {
  it.each(['/results/new-copy?detection=234', '/login'])('preserves the explicit result link or the normal default for %s', async path => {
    const { container } = render(<MemoryRouter initialEntries={[path]}><Routes>
      <Route path="/login" element={<LoginPage />} />
      <Route element={<RequireAuth />}><Route path="/results/:jobId" element={<Destination />} />
        <Route path="/projects" element={<Destination />} /></Route>
    </Routes></MemoryRouter>)
    await screen.findByRole('button', { name: /Sign in/i })
    fireEvent.change(container.querySelector('input[type=text]')!, { target: { value: 'user1' } })
    fireEvent.change(container.querySelector('input[type=password]')!, { target: { value: 'password' } })
    fireEvent.submit(container.querySelector('form')!)
    expect(await screen.findByText('Loaded ' + (path === '/login' ? '/projects' : path))).toBeInTheDocument()
  })
})
