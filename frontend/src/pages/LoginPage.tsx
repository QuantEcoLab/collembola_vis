import { useState } from 'react'
import { useLocation, useNavigate } from 'react-router-dom'
import { Eye, EyeOff, Layers, LockKeyhole, Ruler, ScanEye, UserRound } from 'lucide-react'
import { useAuthStore } from '../store/authStore'
import springtail from '../assets/login-springtail.webp'
import './LoginPage.css'

export default function LoginPage() {
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const [showPassword, setShowPassword] = useState(false)
  const login = useAuthStore((s) => s.login)
  const navigate = useNavigate()
  const location = useLocation()

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    setError('')
    setLoading(true)
    try {
      const body = new URLSearchParams()
      body.append('username', username)
      body.append('password', password)
      const base = import.meta.env.BASE_URL.replace(/\/$/, '')
      const res = await fetch(`${base}/api/auth/login`, { method: 'POST', body })
      if (!res.ok) {
        const data = await res.json().catch(() => ({}))
        throw new Error(data.detail || 'Login failed')
      }
      const data = await res.json()
      const token = data.access_token
      // Fetch role from /me using the new token
      const meRes = await fetch(`${base}/api/auth/me`, {
        headers: { Authorization: `Bearer ${token}` },
      })
      const me = meRes.ok ? await meRes.json() : { role: 'user' }
      login(token, me.role ?? 'user', me.username)
      navigate(typeof location.state?.from === 'string' ? location.state.from : '/projects', { replace: true })
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Login failed')
    } finally {
      setLoading(false)
    }
  }

  return (
    <main className="collemetra-login">
      <svg className="login-landscape" viewBox="0 0 1670 942" preserveAspectRatio="none" aria-hidden="true">
        <defs>
          <radialGradient id="login-green">
            <stop offset="0" stopColor="#4b7b4b" />
            <stop offset=".55" stopColor="#97ba91" />
            <stop offset="1" stopColor="#dae7d1" />
          </radialGradient>
          <linearGradient id="login-cream" x2="1" y2="1">
            <stop stopColor="#f9f6f1" />
            <stop offset="1" stopColor="#f7f4ef" />
          </linearGradient>
        </defs>
        <path fill="url(#login-green)" d="M0 0H1670V942H0Z" />
        <path fill="#eef0e5" opacity=".7" d="M430 0H1220C990 52 874 186 828 392L757 687C709 834 520 915 387 942H0V193C100 79 240 21 275 0Z" />
        <path fill="url(#login-cream)" d="M0 193C100 79 240 21 275 0H978C852 95 807 215 788 361L887 642C943 791 725 897 571 942H387C224 890 131 805 0 845Z" />
        <path fill="#eaf0df" opacity=".68" d="M1120 942C1379 889 1533 752 1670 583V767C1526 865 1403 920 1260 942Z" />
      </svg>

      <section className="login-content" aria-label="Sign in to Collemetra">
        <header className="login-brand">
          <svg className="login-logo" viewBox="0 0 120 110" fill="none" stroke="currentColor" strokeWidth="2.3" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
            <path d="M4 30V15q0-4 4-4h15m74 0h15q4 0 4 4v15M4 78v15q0 4 4 4h15m74 0h15q4 0 4-4V78" />
            <path fill="#bad0b8" d="M23 68c-5-11 7-29 24-33 11-3 20 0 25 5l8-3 6 7-7 7c-9 16-31 24-56 17Z" />
            <path d="m77 38 2-9m5 11 10-13m-8 16 15-2 4 3m-20 2 15 6m-29 0 10 4 4 12M62 58l8 10-4 12M52 63l2 12-10 10m-2-18-8 11-8 2m34-41 3 7m-36 16 10-10" />
          </svg>
          <div className="login-wordmark">
            <h1>Collemetra</h1>
            <p>Springtail detection &amp; morphometric analysis</p>
          </div>
        </header>

        <form onSubmit={handleSubmit} className="login-form" aria-busy={loading}>
          <div className="login-field">
            <label htmlFor="login-username"><UserRound aria-hidden="true" />Username</label>
            <input
              id="login-username"
              name="username"
              autoComplete="username"
              type="text"
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              required
              autoFocus
            />
          </div>
          <div className="login-field">
            <label htmlFor="login-password"><LockKeyhole aria-hidden="true" />Password</label>
            <div className="login-password-wrap">
              <input
                id="login-password"
                name="password"
                autoComplete="current-password"
                type={showPassword ? 'text' : 'password'}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                required
              />
              <button
                className="login-password-toggle"
                type="button"
                onClick={() => setShowPassword((visible) => !visible)}
                aria-label={showPassword ? 'Hide password' : 'Show password'}
                aria-pressed={showPassword}
              >
                {showPassword ? <EyeOff aria-hidden="true" /> : <Eye aria-hidden="true" />}
              </button>
            </div>
          </div>
          {error && <p className="login-error" role="alert">{error}</p>}
          <button
            type="submit"
            disabled={loading}
            className="login-submit"
          >
            {loading ? 'Signing in…' : 'Sign in'}
          </button>
        </form>
      </section>

      <div className="login-science" aria-hidden="true">
        <img className="login-springtail" src={springtail} alt="" />
      </div>
      <ul className="login-features" aria-label="Analysis capabilities">
        <li><ScanEye aria-hidden="true" /><span>Detection</span></li>
        <li><Layers aria-hidden="true" /><span>Segmentation</span></li>
        <li><Ruler aria-hidden="true" /><span>Measurement</span></li>
      </ul>
    </main>
  )
}
