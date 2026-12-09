import React, { useState, useMemo, useEffect } from 'react';
import {
  Cpu,
  FlaskConical,
  Image as ImageIcon,
  Code2,
  Info,
  GitBranch,
  ExternalLink,
  CheckCircle2,
  Clock,
  ChevronRight,
  FileCode,
  ArrowUpRight,
  Lock,
  Unlock,
  Save,
  RotateCcw,
  Loader2,
  X,
} from 'lucide-react';
import repoData from './data/repoData.json';
import initialContent from './data/portalContent.json';
import { MathBlock, RichMathText } from './components/MathBlock';
import { CodeViewer } from './components/CodeViewer';
import { CsvTable } from './components/CsvTable';
import { ContentCover, COLLAB_STORAGE_KEY, COLLAB_PASSCODE } from './components/ContentCover';
import { ImageLightbox } from './components/ImageLightbox';

const GITHUB_OWNER = 'saarinenemma';
const GITHUB_REPO = 'FasterRPW';
const GITHUB_BRANCH = 'main';
const CONTENT_FILE_PATH = 'web/src/data/portalContent.json';
const TOKEN_STORAGE_KEY = 'faster_rpw_admin_pat';

const TABS = [
  { id: 'algorithms', label: 'Algorithms', icon: Cpu },
  { id: 'experiments', label: 'Experiments', icon: FlaskConical },
  { id: 'visualizations', label: 'Visualizations', icon: ImageIcon },
  { id: 'codebase', label: 'Codebase', icon: Code2 },
  { id: 'about', label: 'About', icon: Info },
];

const BASE_URL = import.meta.env.BASE_URL || '/';

function encodeBase64Utf8(str) {
  const bytes = new TextEncoder().encode(str);
  let binary = '';
  for (let i = 0; i < bytes.length; i += 1) {
    binary += String.fromCharCode(bytes[i]);
  }
  return btoa(binary);
}

function StatusBadge({ status }) {
  const isDone = status === 'Implemented' || status === 'Completed';
  return (
    <span
      className={`inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-xs font-medium ${
        isDone
          ? 'bg-emerald-50 text-emerald-700 border border-emerald-200'
          : 'bg-amber-50 text-amber-700 border border-amber-200'
      }`}
    >
      {isDone ? <CheckCircle2 className="w-3 h-3" /> : <Clock className="w-3 h-3" />}
      {status}
    </span>
  );
}

function EditableText({
  isAdmin,
  value,
  onChange,
  multiline = false,
  className = '',
  inputClassName = '',
}) {
  if (!isAdmin) {
    return <RichMathText text={value} className={className} />;
  }

  const baseEditStyles =
    'w-full rounded-lg border border-indigo-300 bg-indigo-50/40 px-2.5 py-1.5 text-slate-900 font-mono text-xs focus:border-indigo-600 focus:bg-white focus:outline-none focus:ring-2 focus:ring-indigo-500/20 transition';

  const hasMath = /\$.+?\$/.test(value || '');

  return (
    <div className="space-y-1.5 w-full">
      {multiline ? (
        <textarea
          value={value || ''}
          rows={Math.max(2, Math.min(8, Math.ceil((value || '').length / 85)))}
          onChange={(e) => onChange(e.target.value)}
          className={`${baseEditStyles} leading-relaxed ${inputClassName}`}
        />
      ) : (
        <input
          type="text"
          value={value || ''}
          onChange={(e) => onChange(e.target.value)}
          className={`${baseEditStyles} ${inputClassName}`}
        />
      )}
      {hasMath && (
        <div className="rounded-md bg-slate-50 border border-slate-200 px-2.5 py-1.5 text-xs text-slate-700">
          <span className="text-[10px] font-semibold uppercase tracking-wider text-indigo-600 mr-1.5">
            KaTeX Preview:
          </span>
          <RichMathText text={value} />
        </div>
      )}
    </div>
  );
}

function getVisibilityTier(item) {
  if (!item) return 'published';
  if (item.visibility) return item.visibility;
  if (item.unpublished || item.status === 'Unpublished' || item.status === 'In Progress') {
    return 'unpublished';
  }
  if (item.prePublished || item.status === 'Pre-Published' || item.status === 'Under Review') {
    return 'pre-published';
  }
  return 'published';
}

function VisibilityDropdown({ isAdmin, tier, onChange }) {
  if (!isAdmin) return null;
  const styles = {
    published: 'bg-emerald-50 text-emerald-800 border-emerald-200',
    'pre-published': 'bg-indigo-50 text-indigo-800 border-indigo-200',
    unpublished: 'bg-amber-100 text-amber-900 border-amber-300',
  };
  return (
    <select
      value={tier}
      onChange={(e) => onChange(e.target.value)}
      title="Set 3-tier visibility: Published (all open), Pre-Published (summary & plots open; proofs/code gated), Unpublished (only title open)"
      className={`px-2.5 py-1 rounded-full text-xs font-medium border cursor-pointer focus:outline-none focus:ring-2 focus:ring-indigo-500/30 ${styles[tier] || styles.published}`}
    >
      <option value="published">Published (All Open)</option>
      <option value="pre-published">Pre-Published (Code/Proofs Gated)</option>
      <option value="unpublished">Unpublished (Title Only)</option>
    </select>
  );
}

export default function App() {
  const [content, setContent] = useState(initialContent);
  const [savedSnapshot, setSavedSnapshot] = useState(() =>
    JSON.stringify(initialContent)
  );

  // Admin state
  const [adminToken, setAdminToken] = useState(
    () => sessionStorage.getItem(TOKEN_STORAGE_KEY) || ''
  );
  const [isAdmin, setIsAdmin] = useState(false);
  const [showAuthModal, setShowAuthModal] = useState(false);
  const [tokenInput, setTokenInput] = useState('');
  const [authError, setAuthError] = useState('');
  const [isVerifyingAuth, setIsVerifyingAuth] = useState(false);
  const [isSaving, setIsSaving] = useState(false);
  const [saveBanner, setSaveBanner] = useState(null);

  // Coauthor spoiler-cover state (passcode: Dijkstra)
  const [isCollabUnlocked, setIsCollabUnlocked] = useState(
    () => sessionStorage.getItem(COLLAB_STORAGE_KEY) === 'true'
  );
  const [showCollabModal, setShowCollabModal] = useState(false);
  const [lightboxImage, setLightboxImage] = useState(null);
  const [collabInput, setCollabInput] = useState('');
  const [collabError, setCollabError] = useState('');

  const handleCollabUnlock = (e) => {
    e.preventDefault();
    if (collabInput.trim() === COLLAB_PASSCODE) {
      sessionStorage.setItem(COLLAB_STORAGE_KEY, 'true');
      setIsCollabUnlocked(true);
      setShowCollabModal(false);
      setCollabInput('');
      setCollabError('');
    } else {
      setCollabError('Incorrect coauthor passcode.');
    }
  };


  const ALGORITHMS = content.ALGORITHMS || [];
  const EXPERIMENTS = content.EXPERIMENTS || [];
  const VISUALIZATIONS = content.VISUALIZATIONS || [];
  const ENGINEERING_NOTES = content.ENGINEERING_NOTES || [];

  const [activeTab, setActiveTab] = useState('algorithms');
  const [selectedAlgoId, setSelectedAlgoId] = useState(ALGORITHMS[0]?.id || '');
  const [selectedExpId, setSelectedExpId] = useState(EXPERIMENTS[0]?.id || '');
  const [selectedModuleFile, setSelectedModuleFile] = useState(
    repoData.modules[0]?.file || ''
  );
  const [moduleFilter, setModuleFilter] = useState('all');

  const isDirty = useMemo(
    () => JSON.stringify(content) !== savedSnapshot,
    [content, savedSnapshot]
  );

  // Re-verify stored session token on mount
  useEffect(() => {
    if (!adminToken) return;
    let cancelled = false;
    fetch(`https://api.github.com/repos/${GITHUB_OWNER}/${GITHUB_REPO}`, {
      headers: {
        Authorization: `Bearer ${adminToken}`,
        Accept: 'application/vnd.github+json',
      },
    })
      .then((res) => (res.ok ? res.json() : null))
      .then((repo) => {
        if (!cancelled && repo?.permissions?.push) {
          setIsAdmin(true);
        } else if (!cancelled) {
          sessionStorage.removeItem(TOKEN_STORAGE_KEY);
          setAdminToken('');
        }
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [adminToken]);

  const handleAdminLogin = async (e) => {
    e.preventDefault();
    const trimmed = tokenInput.trim();
    if (!trimmed) return;
    setIsVerifyingAuth(true);
    setAuthError('');

    try {
      const res = await fetch(
        `https://api.github.com/repos/${GITHUB_OWNER}/${GITHUB_REPO}`,
        {
          headers: {
            Authorization: `Bearer ${trimmed}`,
            Accept: 'application/vnd.github+json',
          },
        }
      );
      if (!res.ok) {
        throw new Error('Token rejected by GitHub. Check that it is valid and not expired.');
      }
      const repo = await res.json();
      if (!repo?.permissions?.push) {
        throw new Error(
          'Token is valid for reading, but lacks "Contents: Read and write" permission on this repository.'
        );
      }
      sessionStorage.setItem(TOKEN_STORAGE_KEY, trimmed);
      setAdminToken(trimmed);
      setIsAdmin(true);
      setShowAuthModal(false);
      setTokenInput('');
    } catch (err) {
      setAuthError(err.message || 'Unable to verify token.');
    } finally {
      setIsVerifyingAuth(false);
    }
  };

  const handleAdminLogout = () => {
    sessionStorage.removeItem(TOKEN_STORAGE_KEY);
    setAdminToken('');
    setIsAdmin(false);
    setSaveBanner(null);
  };

  const handleDiscardChanges = () => {
    setContent(JSON.parse(savedSnapshot));
    setSaveBanner(null);
  };

  const handlePublishChanges = async () => {
    if (!adminToken || !isDirty) return;
    setIsSaving(true);
    setSaveBanner(null);

    try {
      const apiUrl = `https://api.github.com/repos/${GITHUB_OWNER}/${GITHUB_REPO}/contents/${CONTENT_FILE_PATH}`;
      const headers = {
        Authorization: `Bearer ${adminToken}`,
        Accept: 'application/vnd.github+json',
        'Content-Type': 'application/json',
      };

      // 1. Fetch current file SHA from main
      const getRes = await fetch(`${apiUrl}?ref=${GITHUB_BRANCH}`, { headers });
      if (!getRes.ok) {
        throw new Error(`Failed to fetch current file SHA (${getRes.status}).`);
      }
      const fileMeta = await getRes.json();

      // 2. Commit updated JSON directly to main
      const formattedJson = JSON.stringify(content, null, 2) + '\n';
      const putRes = await fetch(apiUrl, {
        method: 'PUT',
        headers,
        body: JSON.stringify({
          message: 'Update portal copy via Admin inline editor',
          content: encodeBase64Utf8(formattedJson),
          sha: fileMeta.sha,
          branch: GITHUB_BRANCH,
        }),
      });

      if (!putRes.ok) {
        const errBody = await putRes.json().catch(() => ({}));
        throw new Error(errBody.message || `GitHub commit failed (${putRes.status}).`);
      }

      setSavedSnapshot(JSON.stringify(content));
      setSaveBanner({
        type: 'success',
        text: 'Committed to main! GitHub Pages will reflect your edits once the deploy action finishes (~1 min).',
      });
    } catch (err) {
      setSaveBanner({
        type: 'error',
        text: err.message || 'Failed to commit changes to GitHub.',
      });
    } finally {
      setIsSaving(false);
    }
  };

  // Field updaters
  const updateAlgorithm = (id, field, value) => {
    setContent((prev) => ({
      ...prev,
      ALGORITHMS: prev.ALGORITHMS.map((a) =>
        a.id === id ? { ...a, [field]: value } : a
      ),
    }));
  };

  const updateExperiment = (id, field, value) => {
    setContent((prev) => ({
      ...prev,
      EXPERIMENTS: prev.EXPERIMENTS.map((e) =>
        e.id === id ? { ...e, [field]: value } : e
      ),
    }));
  };

  const updateEngineeringNote = (index, field, value) => {
    setContent((prev) => ({
      ...prev,
      ENGINEERING_NOTES: prev.ENGINEERING_NOTES.map((note, idx) =>
        idx === index ? { ...note, [field]: value } : note
      ),
    }));
  };

  const updateVisualization = (visItem, field, value) => {
    setContent((prev) => {
      const exists = prev.VISUALIZATIONS.some(
        (v) => v.assetName === visItem.assetName
      );
      if (exists) {
        return {
          ...prev,
          VISUALIZATIONS: prev.VISUALIZATIONS.map((v) =>
            v.assetName === visItem.assetName ? { ...v, [field]: value } : v
          ),
        };
      }
      // Promote auto-synced placeholder into curated VISUALIZATIONS
      const promoted = {
        id: `vis-${visItem.assetName.replace(/[^a-zA-Z0-9]+/g, '-').toLowerCase()}`,
        assetName: visItem.assetName,
        title: visItem.title,
        tag: visItem.assetName.endsWith('.gif') ? 'Animated GIF' : 'Paper Figure',
        takeaway: visItem.takeaway,
        explanation: visItem.explanation,
        relatedAlgorithms: ['rpw-pruned'],
        [field]: value,
      };
      return {
        ...prev,
        VISUALIZATIONS: [...prev.VISUALIZATIONS, promoted],
      };
    });
  };

  const selectedAlgo = useMemo(
    () => ALGORITHMS.find((a) => a.id === selectedAlgoId) || ALGORITHMS[0],
    [ALGORITHMS, selectedAlgoId]
  );

  const selectedExp = useMemo(
    () => EXPERIMENTS.find((e) => e.id === selectedExpId) || EXPERIMENTS[0],
    [EXPERIMENTS, selectedExpId]
  );

  const matchedCsv = useMemo(() => {
    if (!selectedExp?.csvMatch) return null;
    const key = Object.keys(repoData.csvs || {}).find((k) =>
      k.includes(selectedExp.csvMatch)
    );
    return key ? repoData.csvs[key] : null;
  }, [selectedExp]);

  const filteredModules = useMemo(() => {
    if (moduleFilter === 'all') return repoData.modules;
    return repoData.modules.filter((m) => m.category === moduleFilter);
  }, [moduleFilter]);

  const selectedModule = useMemo(
    () =>
      repoData.modules.find((m) => m.file === selectedModuleFile) ||
      filteredModules[0],
    [selectedModuleFile, filteredModules]
  );

  const allVisualizations = useMemo(() => {
    const curatedNames = new Set(VISUALIZATIONS.map((v) => v.assetName));
    const autoItems = (repoData.assets || [])
      .filter((asset) => !curatedNames.has(asset.name))
      .map((asset) => {
        const title = asset.name
          .replace(/\.[^.]+$/, '')
          .replace(/[_-]+/g, ' ')
          .trim();
        return {
          id: `auto-${asset.name}`,
          assetName: asset.name,
          title,
          tag: asset.ext === 'gif' ? 'Animated GIF (Needs Caption)' : 'Needs Caption',
          takeaway: `Caption under construction for ${title}`,
          explanation: `Auto-synced from ${asset.source}. Enable Admin Edit mode to write a permanent caption here.`,
          relatedAlgorithms: [],
          isPlaceholder: true,
        };
      });
    return [...VISUALIZATIONS, ...autoItems];
  }, [VISUALIZATIONS]);

  const jumpToAlgorithm = (id) => {
    setSelectedAlgoId(id);
    setActiveTab('algorithms');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const jumpToExperiment = (id) => {
    setSelectedExpId(id);
    setActiveTab('experiments');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  return (
    <div className="min-h-screen flex flex-col pb-20">
      {/* Top Header */}
      <header className="bg-white border-b border-slate-200 sticky top-0 z-30">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="flex flex-wrap items-center justify-between py-4 gap-4">
            <div>
              <h1 className="text-xl font-bold tracking-tight text-slate-900">
                FasterRPW Research Portal
              </h1>
              <p className="text-xs text-slate-500">
                RPW-Pruned, ICML 2025 Solvers, Benchmarks & Engineering Notes
              </p>
            </div>
            <div className="flex items-center gap-2.5 text-xs text-slate-600">
              {repoData.git?.commit && (
                <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-slate-100 font-mono">
                  <GitBranch className="w-3.5 h-3.5 text-indigo-600" />
                  {repoData.git.branch}@{repoData.git.commit}
                </span>
              )}

              {!isCollabUnlocked && !isAdmin ? (
                <button
                  onClick={() => {
                    setCollabError('');
                    setShowCollabModal(true);
                  }}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md border border-amber-300 bg-amber-50/70 text-amber-800 hover:bg-amber-100 transition font-medium cursor-pointer"
                >
                  <Lock className="w-3.5 h-3.5 text-amber-600" />
                  Coauthor Preview
                </button>
              ) : isCollabUnlocked && !isAdmin ? (
                <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-emerald-50 border border-emerald-200 text-emerald-700 font-medium">
                  <Unlock className="w-3.5 h-3.5" />
                  Coauthor Unlocked
                </span>
              ) : null}

              {!isAdmin ? (
                <button
                  onClick={() => {
                    setAuthError('');
                    setShowAuthModal(true);
                  }}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md border border-slate-300 bg-white text-slate-700 hover:bg-slate-50 transition font-medium cursor-pointer"
                >
                  <Lock className="w-3.5 h-3.5 text-slate-500" />
                  I&apos;m an Admin
                </button>
              ) : (
                <button
                  onClick={handleAdminLogout}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-indigo-600 text-white hover:bg-indigo-700 transition font-medium cursor-pointer"
                  title="Exit Admin Edit Mode"
                >
                  <Unlock className="w-3.5 h-3.5" />
                  Admin Mode Active (Exit)
                </button>
              )}

              <a
                href={`https://github.com/${GITHUB_OWNER}/${GITHUB_REPO}`}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1 px-3 py-1.5 rounded-md bg-slate-900 text-white hover:bg-slate-800 transition font-medium"
              >
                GitHub <ExternalLink className="w-3.5 h-3.5" />
              </a>
            </div>
          </div>

          {/* Navigation Tabs */}
          <nav className="flex space-x-1 overflow-x-auto -mb-px">
            {TABS.map(({ id, label, icon: Icon }) => {
              const active = activeTab === id;
              return (
                <button
                  key={id}
                  onClick={() => setActiveTab(id)}
                  className={`flex items-center gap-2 px-4 py-2.5 text-sm font-medium border-b-2 transition whitespace-nowrap cursor-pointer ${
                    active
                      ? 'border-indigo-600 text-indigo-600'
                      : 'border-transparent text-slate-600 hover:text-slate-900 hover:border-slate-300'
                  }`}
                >
                  <Icon className="w-4 h-4" />
                  {label}
                </button>
              );
            })}
          </nav>
        </div>
      </header>

      {/* Admin Password (PAT) Modal */}
      {showAuthModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 backdrop-blur-xs p-4">
          <div className="bg-white rounded-2xl border border-slate-200 shadow-xl max-w-md w-full p-6 space-y-4">
            <div className="flex items-center justify-between">
              <h3 className="text-lg font-bold text-slate-900 flex items-center gap-2">
                <Lock className="w-4 h-4 text-indigo-600" />
                Unlock Admin Editing
              </h3>
              <button
                onClick={() => setShowAuthModal(false)}
                className="text-slate-400 hover:text-slate-600 cursor-pointer"
              >
                <X className="w-5 h-5" />
              </button>
            </div>
            <p className="text-xs text-slate-600 leading-relaxed">
              Enter your fine-grained GitHub Personal Access Token scoped to{' '}
              <code className="font-mono bg-slate-100 px-1 py-0.5 rounded">
                {GITHUB_OWNER}/{GITHUB_REPO}
              </code>{' '}
              (<strong>Contents: Read and write</strong>). Saving commits your text
              updates directly to <code className="font-mono">main</code>.
            </p>
            <form onSubmit={handleAdminLogin} className="space-y-3">
              <input
                type="password"
                placeholder="github_pat_..."
                value={tokenInput}
                onChange={(e) => setTokenInput(e.target.value)}
                autoFocus
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm font-mono focus:border-indigo-600 focus:outline-none focus:ring-2 focus:ring-indigo-500/20"
              />
              {authError && (
                <p className="text-xs text-rose-600 bg-rose-50 border border-rose-200 rounded-lg p-2.5">
                  {authError}
                </p>
              )}
              <div className="flex justify-end gap-2 pt-1">
                <button
                  type="button"
                  onClick={() => setShowAuthModal(false)}
                  className="px-3.5 py-1.5 rounded-lg border border-slate-200 text-xs font-medium text-slate-600 hover:bg-slate-50 cursor-pointer"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  disabled={isVerifyingAuth || !tokenInput.trim()}
                  className="inline-flex items-center gap-1.5 px-4 py-1.5 rounded-lg bg-indigo-600 text-white text-xs font-medium hover:bg-indigo-700 disabled:opacity-50 cursor-pointer"
                >
                  {isVerifyingAuth && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
                  Unlock Editor
                </button>
              </div>
            </form>
          </div>
        </div>
      )}

      {/* Main Content */}
      {/* Coauthor Passcode Modal */}
      {showCollabModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 backdrop-blur-xs p-4">
          <div className="bg-white rounded-2xl border border-slate-200 shadow-xl max-w-sm w-full p-6 space-y-4">
            <div className="flex items-center justify-between">
              <h3 className="text-lg font-bold text-slate-900 flex items-center gap-2">
                <Lock className="w-4 h-4 text-amber-600" />
                Coauthor Preview Access
              </h3>
              <button
                type="button"
                onClick={() => setShowCollabModal(false)}
                className="text-slate-400 hover:text-slate-600 cursor-pointer"
              >
                <X className="w-5 h-5" />
              </button>
            </div>
            <p className="text-xs text-slate-600 leading-relaxed">
              Enter the lab coauthor passcode to reveal unpublished algorithms, preliminary benchmarks, and draft figures.
            </p>
            <form onSubmit={handleCollabUnlock} className="space-y-3">
              <input
                type="password"
                placeholder="Enter passcode..."
                value={collabInput}
                onChange={(e) => setCollabInput(e.target.value)}
                autoFocus
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-indigo-600 focus:outline-none focus:ring-2 focus:ring-indigo-500/20"
              />
              {collabError && (
                <p className="text-xs text-rose-600 bg-rose-50 border border-rose-200 rounded-lg p-2">
                  {collabError}
                </p>
              )}
              <div className="flex justify-end gap-2 pt-1">
                <button
                  type="button"
                  onClick={() => setShowCollabModal(false)}
                  className="px-3.5 py-1.5 rounded-lg border border-slate-200 text-xs font-medium text-slate-600 hover:bg-slate-50 cursor-pointer"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  className="px-4 py-1.5 rounded-lg bg-indigo-600 text-white text-xs font-medium hover:bg-indigo-700 cursor-pointer"
                >
                  Reveal Content
                </button>
              </div>
            </form>
          </div>
        </div>
      )}

      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-8">
        {/* TAB 1: ALGORITHMS */}
        {activeTab === 'algorithms' && selectedAlgo && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            <aside className="lg:col-span-4 space-y-2">
              <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-3">
                Solvers & Baselines ({ALGORITHMS.length})
              </h2>
              {ALGORITHMS.map((algo) => {
                const active = algo.id === selectedAlgo.id;
                return (
                  <button
                    key={algo.id}
                    onClick={() => setSelectedAlgoId(algo.id)}
                    className={`w-full text-left p-4 rounded-xl border transition cursor-pointer ${
                      active
                        ? 'bg-indigo-50/70 border-indigo-300 shadow-sm'
                        : 'bg-white border-slate-200 hover:border-slate-300'
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2 mb-1">
                      <span className="font-semibold text-sm text-slate-900">
                        {algo.name}
                      </span>
                      <ChevronRight
                        className={`w-4 h-4 shrink-0 mt-0.5 ${
                          active ? 'text-indigo-600' : 'text-slate-400'
                        }`}
                      />
                    </div>
                    <div className="flex items-center gap-2 mt-2">
                      <StatusBadge status={algo.status} />
                      <span className="text-xs text-slate-500">{algo.category}</span>
                    </div>
                  </button>
                );
              })}
            </aside>

            <section className="lg:col-span-8 space-y-6">
              {(() => {
                const algoTier = getVisibilityTier(selectedAlgo);
                const algoUnlocked = isCollabUnlocked || isAdmin;
                const coverAlgoAll = algoTier === 'unpublished';
                const coverAlgoSensitive = algoTier === 'unpublished' || algoTier === 'pre-published';
                return (
                  <>
              <div className="bg-white rounded-xl border border-slate-200 p-6 space-y-5">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div className="flex-1 min-w-[260px] space-y-2">
                    <h2 className="text-2xl font-bold text-slate-900">
                      <EditableText
                        isAdmin={isAdmin}
                        value={selectedAlgo.name}
                        onChange={(val) =>
                          updateAlgorithm(selectedAlgo.id, 'name', val)
                        }
                        inputClassName="text-xl font-bold"
                      />
                    </h2>
                    <div className="text-sm text-slate-600">
                      <EditableText
                        isAdmin={isAdmin}
                        multiline
                        value={selectedAlgo.summary}
                        onChange={(val) =>
                          updateAlgorithm(selectedAlgo.id, 'summary', val)
                        }
                        inputClassName="text-sm"
                      />
                    </div>
                  </div>
                  <div className="flex flex-wrap items-center gap-2">
                    <VisibilityDropdown
                      isAdmin={isAdmin}
                      tier={algoTier}
                      onChange={(val) => {
                        updateAlgorithm(selectedAlgo.id, 'visibility', val);
                        updateAlgorithm(selectedAlgo.id, 'unpublished', val === 'unpublished');
                      }}
                    />
                    <StatusBadge status={selectedAlgo.status} />
                  </div>
                </div>

                <ContentCover isCovered={coverAlgoAll} isUnlocked={algoUnlocked} onUnlockClick={() => setShowCollabModal(true)}>
                <div className="space-y-5">

                {selectedAlgo.scalingProfile && (
                  <div className="rounded-xl bg-slate-50 border border-slate-200 p-4 space-y-3">
                    <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-600">
                      Solver Regime, Scaling Laws ($p, d, n$) &amp; Metric Spaces
                    </h3>
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
                      <div className="bg-white rounded-lg border border-slate-200 p-3">
                        <span className="font-semibold text-indigo-700 block mb-0.5">Dependence on Order $p$</span>
                        <EditableText
                          isAdmin={isAdmin}
                          multiline
                          value={selectedAlgo.scalingProfile.pScaling}
                          onChange={(val) =>
                            updateAlgorithm(selectedAlgo.id, 'scalingProfile', {
                              ...selectedAlgo.scalingProfile,
                              pScaling: val,
                            })
                          }
                        />
                      </div>
                      <div className="bg-white rounded-lg border border-slate-200 p-3">
                        <span className="font-semibold text-indigo-700 block mb-0.5">Dependence on Dimension $d$</span>
                        <EditableText
                          isAdmin={isAdmin}
                          multiline
                          value={selectedAlgo.scalingProfile.dScaling}
                          onChange={(val) =>
                            updateAlgorithm(selectedAlgo.id, 'scalingProfile', {
                              ...selectedAlgo.scalingProfile,
                              dScaling: val,
                            })
                          }
                        />
                      </div>
                      <div className="bg-white rounded-lg border border-slate-200 p-3">
                        <span className="font-semibold text-indigo-700 block mb-0.5">Dependence on Sample Size $n$</span>
                        <EditableText
                          isAdmin={isAdmin}
                          multiline
                          value={selectedAlgo.scalingProfile.nScaling}
                          onChange={(val) =>
                            updateAlgorithm(selectedAlgo.id, 'scalingProfile', {
                              ...selectedAlgo.scalingProfile,
                              nScaling: val,
                            })
                          }
                        />
                      </div>
                      <div className="bg-white rounded-lg border border-slate-200 p-3">
                        <span className="font-semibold text-indigo-700 block mb-0.5">Supported Metric Spaces &amp; Sweet Spot</span>
                        <EditableText
                          isAdmin={isAdmin}
                          multiline
                          value={selectedAlgo.scalingProfile.metricSpaces}
                          onChange={(val) =>
                            updateAlgorithm(selectedAlgo.id, 'scalingProfile', {
                              ...selectedAlgo.scalingProfile,
                              metricSpaces: val,
                            })
                          }
                        />
                      </div>
                    </div>
                  </div>
                )}

                <div className="border-t border-slate-100 pt-4">
                  <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-2">
                    Background & Notes
                  </h3>
                  <div className="text-sm text-slate-700 leading-relaxed">
                    <EditableText
                      isAdmin={isAdmin}
                      multiline
                      value={selectedAlgo.bio}
                      onChange={(val) =>
                        updateAlgorithm(selectedAlgo.id, 'bio', val)
                      }
                      inputClassName="text-sm"
                    />
                  </div>
                </div>

                <ContentCover isCovered={coverAlgoSensitive} isUnlocked={algoUnlocked} onUnlockClick={() => setShowCollabModal(true)}>
                <div className="space-y-5">
                <div>
                  <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-2">
                    Pseudocode
                  </h3>
                  <pre className="p-4 rounded-lg bg-slate-50 border border-slate-200 text-xs font-mono text-slate-800 overflow-x-auto leading-relaxed">
                    {selectedAlgo.pseudocode}
                  </pre>
                </div>

                {(() => {
                  const proofList =
                    selectedAlgo.proofs && selectedAlgo.proofs.length > 0
                      ? selectedAlgo.proofs
                      : selectedAlgo.proofTex
                      ? [
                          {
                            id: 'legacy-proof',
                            role: 'Theoretical Guarantee',
                            title: selectedAlgo.proofTitle || 'Proof / Theoretical Note',
                            statementTex: selectedAlgo.proofTex,
                            explanation: selectedAlgo.proofNotes || '',
                          },
                        ]
                      : [];

                  if (proofList.length === 0) return null;

                  const updateProofItem = (idx, field, val) => {
                    if (!selectedAlgo.proofs) {
                      if (field === 'title') updateAlgorithm(selectedAlgo.id, 'proofTitle', val);
                      if (field === 'statementTex') updateAlgorithm(selectedAlgo.id, 'proofTex', val);
                      if (field === 'explanation') updateAlgorithm(selectedAlgo.id, 'proofNotes', val);
                      return;
                    }
                    const next = selectedAlgo.proofs.map((p, i) =>
                      i === idx ? { ...p, [field]: val } : p
                    );
                    updateAlgorithm(selectedAlgo.id, 'proofs', next);
                  };

                  return (
                    <div className="space-y-3">
                      <div className="flex items-center justify-between">
                        <h3 className="text-xs font-semibold uppercase tracking-wider text-indigo-800">
                          Theoretical Guarantees &amp; Proofs ({proofList.length})
                        </h3>
                        {isAdmin && selectedAlgo.proofs && (
                          <button
                            type="button"
                            onClick={() =>
                              updateAlgorithm(selectedAlgo.id, 'proofs', [
                                ...selectedAlgo.proofs,
                                {
                                  id: `proof-${Date.now()}`,
                                  role: 'Lemma',
                                  title: 'New Theorem / Lemma',
                                  prelimLabel: '',
                                  statementTex: '',
                                  explanation: '',
                                },
                              ])
                            }
                            className="px-2.5 py-1 rounded-md bg-indigo-600 text-white text-xs font-medium hover:bg-indigo-700 cursor-pointer"
                          >
                            + Add Proof
                          </button>
                        )}
                      </div>

                      {proofList.map((pf, idx) => {
                        const synced = pf.prelimLabel
                          ? repoData.prelimProofs?.[pf.prelimLabel]
                          : null;
                        return (
                          <div
                            key={pf.id || idx}
                            className="rounded-lg bg-indigo-50/50 border border-indigo-100 p-4 space-y-2.5"
                          >
                            <div className="flex flex-wrap items-center justify-between gap-2">
                              <div className="flex-1 min-w-[200px] font-semibold text-xs text-indigo-900">
                                <EditableText
                                  isAdmin={isAdmin}
                                  value={pf.title}
                                  onChange={(val) => updateProofItem(idx, 'title', val)}
                                  inputClassName="text-xs font-semibold"
                                />
                              </div>
                              {pf.role && (
                                <span className="px-2 py-0.5 rounded-full text-[11px] font-medium bg-indigo-100 text-indigo-800 border border-indigo-200">
                                  {pf.role}
                                </span>
                              )}
                            </div>

                            {pf.statementTex && <MathBlock tex={pf.statementTex} />}
                            {isAdmin && (
                              <EditableText
                                isAdmin={isAdmin}
                                value={pf.statementTex}
                                onChange={(val) => updateProofItem(idx, 'statementTex', val)}
                                inputClassName="text-xs font-mono"
                              />
                            )}

                            <div className="text-sm text-slate-700 leading-relaxed">
                              <EditableText
                                isAdmin={isAdmin}
                                multiline
                                value={pf.explanation}
                                onChange={(val) => updateProofItem(idx, 'explanation', val)}
                                inputClassName="text-sm"
                              />
                            </div>

                            {synced?.proof && (
                              <details className="pt-1 border-t border-indigo-100/80 text-xs">
                                <summary className="cursor-pointer font-medium text-indigo-700 hover:text-indigo-900 select-none">
                                  View Full Proof from {synced.sourceFile} ({pf.prelimLabel})
                                </summary>
                                <div className="mt-2 p-3 rounded bg-white border border-indigo-100 text-slate-700 leading-relaxed space-y-2">
                                  <RichMathText text={synced.proof} />
                                </div>
                              </details>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  );
                })()}

                {selectedAlgo.relatedExperiments.length > 0 && (
                  <div>
                    <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-2">
                      Relevant Experiments
                    </h3>
                    <div className="flex flex-wrap gap-2">
                      {selectedAlgo.relatedExperiments.map((expId) => {
                        const exp = EXPERIMENTS.find((e) => e.id === expId);
                        if (!exp) return null;
                        return (
                          <button
                            key={expId}
                            onClick={() => jumpToExperiment(expId)}
                            className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg bg-slate-100 hover:bg-indigo-100 hover:text-indigo-800 text-xs font-medium text-slate-700 transition cursor-pointer"
                          >
                            {exp.title}
                            <ArrowUpRight className="w-3.5 h-3.5" />
                          </button>
                        );
                      })}
                    </div>
                  </div>
                )}
                </div>
                </ContentCover>
                </div>
                </ContentCover>
              </div>

              {/* Actual Code */}
              <div className="space-y-3">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                  Live Repository Code
                </h3>
                <ContentCover isCovered={coverAlgoSensitive} isUnlocked={algoUnlocked} onUnlockClick={() => setShowCollabModal(true)}>
                {selectedAlgo.codeFiles.length > 0 ? (
                  selectedAlgo.codeFiles.map((file) => (
                    <CodeViewer
                      key={file}
                      filename={file}
                      code={repoData.sources?.[file]}
                    />
                  ))
                ) : (
                  <div className="rounded-lg border border-dashed border-slate-300 bg-white p-5 text-sm text-slate-500">
                    External reference or planned milestone — not implemented in this repository.
                  </div>
                )}
                </ContentCover>
              </div>
                  </>
                );
              })()}
            </section>
          </div>
        )}

        {/* TAB 2: EXPERIMENTS */}
        {activeTab === 'experiments' && selectedExp && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            <aside className="lg:col-span-4 space-y-2">
              <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-3">
                Experiment Suites ({EXPERIMENTS.length})
              </h2>
              {EXPERIMENTS.map((exp) => {
                const active = exp.id === selectedExp.id;
                return (
                  <button
                    key={exp.id}
                    onClick={() => setSelectedExpId(exp.id)}
                    className={`w-full text-left p-4 rounded-xl border transition cursor-pointer ${
                      active
                        ? 'bg-indigo-50/70 border-indigo-300 shadow-sm'
                        : 'bg-white border-slate-200 hover:border-slate-300'
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <span className="font-semibold text-sm text-slate-900">
                        {exp.title}
                      </span>
                      <ChevronRight
                        className={`w-4 h-4 shrink-0 mt-0.5 ${
                          active ? 'text-indigo-600' : 'text-slate-400'
                        }`}
                      />
                    </div>
                    <p className="text-xs font-mono text-slate-500 mt-1 truncate">
                      {exp.file}
                    </p>
                    <div className="mt-2">
                      <StatusBadge status={exp.status} />
                    </div>
                  </button>
                );
              })}
            </aside>

            <section className="lg:col-span-8 space-y-6">
              {(() => {
                const expTier = getVisibilityTier(selectedExp);
                const expUnlocked = isCollabUnlocked || isAdmin;
                const coverExpAll = expTier === 'unpublished';
                const coverExpSensitive = expTier === 'unpublished' || expTier === 'pre-published';
                return (
                  <>
              <div className="bg-white rounded-xl border border-slate-200 p-6 space-y-5">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div className="flex-1 min-w-[260px]">
                    <h2 className="text-2xl font-bold text-slate-900">
                      <EditableText
                        isAdmin={isAdmin}
                        value={selectedExp.title}
                        onChange={(val) =>
                          updateExperiment(selectedExp.id, 'title', val)
                        }
                        inputClassName="text-xl font-bold"
                      />
                    </h2>
                    <p className="text-xs font-mono text-slate-500 mt-1">
                      {selectedExp.file}
                    </p>
                  </div>
                  <div className="flex flex-wrap items-center gap-2">
                    <VisibilityDropdown
                      isAdmin={isAdmin}
                      tier={expTier}
                      onChange={(val) => {
                        updateExperiment(selectedExp.id, 'visibility', val);
                        updateExperiment(selectedExp.id, 'unpublished', val === 'unpublished');
                      }}
                    />
                    <StatusBadge status={selectedExp.status} />
                  </div>
                </div>

                <ContentCover isCovered={coverExpAll} isUnlocked={expUnlocked} onUnlockClick={() => setShowCollabModal(true)}>
                <div className="space-y-5">

                <div>
                  <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-1.5">
                    Experimental Design
                  </h3>
                  <div className="text-sm text-slate-700 leading-relaxed">
                    <EditableText
                      isAdmin={isAdmin}
                      multiline
                      value={selectedExp.design}
                      onChange={(val) =>
                        updateExperiment(selectedExp.id, 'design', val)
                      }
                      inputClassName="text-sm"
                    />
                  </div>
                </div>

                <div>
                  <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-1.5">
                    Analysis & Takeaways
                  </h3>
                  <div className="text-sm text-slate-700 leading-relaxed">
                    <EditableText
                      isAdmin={isAdmin}
                      multiline
                      value={selectedExp.analysis}
                      onChange={(val) =>
                        updateExperiment(selectedExp.id, 'analysis', val)
                      }
                      inputClassName="text-sm"
                    />
                  </div>
                </div>

                {selectedExp.proofTex && (
                  <ContentCover isCovered={coverExpSensitive} isUnlocked={expUnlocked} onUnlockClick={() => setShowCollabModal(true)}>
                  <div className="rounded-lg bg-indigo-50/50 border border-indigo-100 p-4">
                    <h3 className="text-xs font-semibold uppercase tracking-wider text-indigo-800 mb-1">
                      Supporting Proof —{' '}
                      <EditableText
                        isAdmin={isAdmin}
                        value={selectedExp.proofTitle}
                        onChange={(val) =>
                          updateExperiment(selectedExp.id, 'proofTitle', val)
                        }
                        inputClassName="text-xs font-semibold mt-1"
                      />
                    </h3>
                    <MathBlock tex={selectedExp.proofTex} />
                    {isAdmin && (
                      <EditableText
                        isAdmin={isAdmin}
                        value={selectedExp.proofTex}
                        onChange={(val) => updateExperiment(selectedExp.id, 'proofTex', val)}
                        inputClassName="text-xs font-mono"
                      />
                    )}
                  </div>
                  </ContentCover>
                )}

                {selectedExp.relatedAlgorithms.length > 0 && (
                  <div className="flex flex-wrap gap-2 pt-2 border-t border-slate-100">
                    {selectedExp.relatedAlgorithms.map((algoId) => {
                      const algo = ALGORITHMS.find((a) => a.id === algoId);
                      if (!algo) return null;
                      return (
                        <button
                          key={algoId}
                          onClick={() => jumpToAlgorithm(algoId)}
                          className="inline-flex items-center gap-1 px-3 py-1 rounded-lg bg-slate-100 hover:bg-indigo-100 hover:text-indigo-800 text-xs font-medium text-slate-700 transition cursor-pointer"
                        >
                          Algorithm: {algo.name}
                          <ArrowUpRight className="w-3.5 h-3.5" />
                        </button>
                      );
                    })}
                  </div>
                )}
                </div>
                </ContentCover>
              </div>

              {/* CSV Results */}
              <ContentCover isCovered={coverExpAll} isUnlocked={expUnlocked} onUnlockClick={() => setShowCollabModal(true)}>
              <div className="bg-white rounded-xl border border-slate-200 p-6 space-y-3">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                  Synced Benchmark Results (CSV)
                </h3>
                <CsvTable dataset={matchedCsv} />
              </div>
              </ContentCover>

              {/* Experiment Code */}
              <div className="space-y-2">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                  Experiment Script
                </h3>
                <ContentCover isCovered={coverExpSensitive} isUnlocked={expUnlocked} onUnlockClick={() => setShowCollabModal(true)}>
                <CodeViewer
                  filename={selectedExp.file}
                  code={repoData.sources?.[selectedExp.file]}
                />
                </ContentCover>
              </div>
                  </>
                );
              })()}
            </section>
          </div>
        )}

        {/* TAB 3: VISUALIZATIONS */}
        {activeTab === 'visualizations' && (
          <div className="space-y-6">
            <div>
              <h2 className="text-2xl font-bold text-slate-900">
                Visualizations & Animated Demos
              </h2>
              <p className="text-sm text-slate-600 mt-1">
                Generated figures and GIFs synced directly from{' '}
                <code className="font-mono text-xs bg-slate-100 px-1.5 py-0.5 rounded">
                  results/plots/
                </code>
                .
              </p>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
              {allVisualizations.map((vis) => {
                const visTier = getVisibilityTier(vis);
                const coverVisBody = visTier === 'unpublished' || Boolean(vis.isPlaceholder);
                return (
                <article
                  key={vis.id}
                  className="bg-white rounded-xl border border-slate-200 overflow-hidden flex flex-col"
                >
                  <div className="px-5 pt-4 pb-3 border-b border-slate-100 flex items-start justify-between gap-2">
                    <h3 className="font-bold text-slate-900 flex-1">
                      <EditableText
                        isAdmin={isAdmin}
                        value={vis.title}
                        onChange={(val) =>
                          updateVisualization(vis, 'title', val)
                        }
                        inputClassName="font-bold text-sm"
                      />
                    </h3>
                    <div className="flex flex-wrap items-center gap-1.5 shrink-0">
                      <VisibilityDropdown
                        isAdmin={isAdmin}
                        tier={visTier}
                        onChange={(val) => {
                          updateVisualization(vis, 'visibility', val);
                          updateVisualization(vis, 'unpublished', val === 'unpublished');
                        }}
                      />
                      <span
                        className={`px-2 py-0.5 rounded-full text-xs font-medium border shrink-0 ${
                          vis.isPlaceholder
                            ? 'bg-amber-50 text-amber-800 border-amber-200'
                            : 'bg-indigo-50 text-indigo-700 border-indigo-200'
                        }`}
                      >
                        {vis.tag}
                      </span>
                    </div>
                  </div>
                  <ContentCover isCovered={coverVisBody} isUnlocked={isCollabUnlocked || isAdmin} onUnlockClick={() => setShowCollabModal(true)}>
                  <div
                    onClick={() =>
                      setLightboxImage({
                        src: `${BASE_URL}assets/${vis.assetName}`,
                        title: vis.title,
                      })
                    }
                    className="bg-slate-950/5 border-b border-slate-200 p-4 flex items-center justify-center min-h-[260px] cursor-zoom-in group relative"
                    title="Click to inspect and zoom"
                  >
                    <img
                      src={`${BASE_URL}assets/${vis.assetName}`}
                      alt={vis.title}
                      className="max-h-[340px] w-auto object-contain rounded transition-transform duration-200 group-hover:scale-[1.01]"
                      loading="lazy"
                    />
                    <span className="absolute bottom-2.5 right-2.5 px-2 py-0.5 rounded bg-slate-900/75 text-white text-[11px] opacity-0 group-hover:opacity-100 transition">
                      Click to zoom
                    </span>
                  </div>
                  <div className="p-5 flex-1 flex flex-col justify-between space-y-4">
                    <div className="space-y-2.5">
                      <div className="hidden">
                        <div className="flex flex-wrap items-center gap-1.5 shrink-0">
                          <span
                            className={`px-2 py-0.5 rounded-full text-xs font-medium border shrink-0 ${
                              vis.isPlaceholder
                                ? 'bg-amber-50 text-amber-800 border-amber-200'
                                : 'bg-indigo-50 text-indigo-700 border-indigo-200'
                            }`}
                          >
                            {vis.tag}
                          </span>
                        </div>
                      </div>
                      <div className="text-sm font-medium text-slate-800">
                        <EditableText
                          isAdmin={isAdmin}
                          multiline
                          value={vis.takeaway}
                          onChange={(val) =>
                            updateVisualization(vis, 'takeaway', val)
                          }
                          inputClassName="text-sm font-medium"
                        />
                      </div>
                      <div className="text-sm text-slate-600 leading-relaxed">
                        <EditableText
                          isAdmin={isAdmin}
                          multiline
                          value={vis.explanation}
                          onChange={(val) =>
                            updateVisualization(vis, 'explanation', val)
                          }
                          inputClassName="text-sm"
                        />
                      </div>
                    </div>
                    <div className="flex flex-wrap gap-2 pt-3 border-t border-slate-100">
                      {vis.relatedAlgorithms.map((algoId) => {
                        const algo = ALGORITHMS.find((a) => a.id === algoId);
                        if (!algo) return null;
                        return (
                          <button
                            key={algoId}
                            onClick={() => jumpToAlgorithm(algoId)}
                            className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md bg-slate-100 hover:bg-indigo-100 hover:text-indigo-800 text-xs font-medium text-slate-700 transition cursor-pointer"
                          >
                            See {algo.name}
                            <ArrowUpRight className="w-3.5 h-3.5" />
                          </button>
                        );
                      })}
                    </div>
                  </div>
                  </ContentCover>
                </article>
                );
              })}
            </div>
          </div>
        )}

        {/* TAB 4: CODEBASE */}
        {activeTab === 'codebase' && (
          <div className="space-y-8">
            {/* Engineering Footnotes */}
            <div>
              <h2 className="text-2xl font-bold text-slate-900">
                Engineering & Implementation Notes
              </h2>
              <p className="text-sm text-slate-600 mt-1">
                Key systems and numerical details that usually end up as footnotes in a paper.
              </p>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4 mt-4">
                {ENGINEERING_NOTES.map((note, idx) => (
                  <div
                    key={idx}
                    className="bg-white rounded-xl border border-slate-200 p-5 space-y-2"
                  >
                    <span className="inline-block px-2.5 py-0.5 rounded-full text-xs font-medium bg-slate-100 text-slate-700">
                      {note.badge}
                    </span>
                    <h3 className="font-bold text-slate-900">
                      <EditableText
                        isAdmin={isAdmin}
                        value={note.title}
                        onChange={(val) =>
                          updateEngineeringNote(idx, 'title', val)
                        }
                        inputClassName="font-bold text-sm"
                      />
                    </h3>
                    <div className="text-sm text-slate-600 leading-relaxed">
                      <EditableText
                        isAdmin={isAdmin}
                        multiline
                        value={note.body}
                        onChange={(val) =>
                          updateEngineeringNote(idx, 'body', val)
                        }
                        inputClassName="text-sm"
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>

            {/* Auto-Synced Module Map */}
            <div className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h2 className="text-xl font-bold text-slate-900">
                    Auto-Synced Module & Dependency Explorer
                  </h2>
                  <p className="text-xs text-slate-500">
                    {repoData.stats.total_files} files ·{' '}
                    {repoData.stats.total_lines.toLocaleString()} lines parsed from repo headers
                  </p>
                </div>
                <div className="flex gap-1.5">
                  {['all', 'src', 'experiments', 'tests'].map((cat) => (
                    <button
                      key={cat}
                      onClick={() => setModuleFilter(cat)}
                      className={`px-3 py-1 rounded-lg text-xs font-medium capitalize cursor-pointer transition ${
                        moduleFilter === cat
                          ? 'bg-slate-900 text-white'
                          : 'bg-white border border-slate-200 text-slate-600 hover:bg-slate-50'
                      }`}
                    >
                      {cat}
                    </button>
                  ))}
                </div>
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
                <div className="lg:col-span-4 space-y-1.5 max-h-[600px] overflow-y-auto pr-1">
                  {filteredModules.map((mod) => {
                    const active = selectedModule?.file === mod.file;
                    return (
                      <button
                        key={mod.file}
                        onClick={() => setSelectedModuleFile(mod.file)}
                        className={`w-full text-left px-3.5 py-2.5 rounded-lg border text-xs transition cursor-pointer ${
                          active
                            ? 'bg-indigo-50 border-indigo-300 text-indigo-900'
                            : 'bg-white border-slate-200 text-slate-700 hover:bg-slate-50'
                        }`}
                      >
                        <div className="flex items-center justify-between gap-2 font-mono font-medium">
                          <span className="truncate flex items-center gap-1.5">
                            <FileCode className="w-3.5 h-3.5 shrink-0 text-indigo-500" />
                            {mod.file}
                          </span>
                          <span className="text-slate-400 shrink-0">{mod.lines}L</span>
                        </div>
                      </button>
                    );
                  })}
                </div>

                <div className="lg:col-span-8 space-y-4">
                  {selectedModule && (
                    <>
                      <div className="bg-white rounded-xl border border-slate-200 p-5 space-y-3">
                        <h3 className="font-mono font-bold text-slate-900 text-sm">
                          {selectedModule.file}
                        </h3>
                        {selectedModule.purpose && (
                          <p className="text-sm text-slate-700 leading-relaxed">
                            {selectedModule.purpose}
                          </p>
                        )}
                        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 pt-2 border-t border-slate-100 text-xs">
                          <div>
                            <span className="font-semibold text-slate-500 uppercase tracking-wider">
                              Internal Dependencies
                            </span>
                            <ul className="mt-1 space-y-1 font-mono text-slate-700">
                              {selectedModule.dependencies.length > 0 ? (
                                selectedModule.dependencies.map((d, i) => (
                                  <li key={i}>• {d}</li>
                                ))
                              ) : (
                                <li className="text-slate-400">None listed</li>
                              )}
                            </ul>
                          </div>
                          <div>
                            <span className="font-semibold text-slate-500 uppercase tracking-wider">
                              Referenced By
                            </span>
                            <ul className="mt-1 space-y-1 font-mono text-slate-700">
                              {selectedModule.referenced_by.length > 0 ? (
                                selectedModule.referenced_by.map((r, i) => (
                                  <li key={i}>• {r}</li>
                                ))
                              ) : (
                                <li className="text-slate-400">None listed</li>
                              )}
                            </ul>
                          </div>
                        </div>
                      </div>
                      <CodeViewer
                        filename={selectedModule.file}
                        code={repoData.sources?.[selectedModule.file]}
                      />
                    </>
                  )}
                </div>
              </div>
            </div>
          </div>
        )}

        {/* TAB 5: ABOUT */}
        {activeTab === 'about' && (
          <div className="max-w-3xl space-y-6">
            <div className="bg-white rounded-xl border border-slate-200 p-6 space-y-4">
              <h2 className="text-2xl font-bold text-slate-900">
                About This Research Portal
              </h2>
              <p className="text-sm text-slate-700 leading-relaxed">
                This web application is a live progress wrapper for the{' '}
                <strong>FasterRPW</strong> research repository, showcasing{' '}
                <strong>RPW-Pruned</strong> alongside our ICML 2025 solvers (
                <strong>RPW-Fixed</strong> and <strong>RPW-ICML-Pub</strong>) and the
                external ICML 2024 <strong>RPW-LMR</strong> heritage baseline.
              </p>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 pt-2">
                <div className="p-4 rounded-lg bg-slate-50 border border-slate-200">
                  <h3 className="font-semibold text-sm text-slate-900 mb-1">
                    How to Navigate
                  </h3>
                  <ul className="text-xs text-slate-600 space-y-1.5 list-disc list-inside">
                    <li>
                      <strong>Algorithms:</strong> Pseudocode, proofs, and live source.
                    </li>
                    <li>
                      <strong>Experiments:</strong> Design, CSV tables, and scaling analysis.
                    </li>
                    <li>
                      <strong>Visualizations:</strong> Animated GIFs & paper figures.
                    </li>
                    <li>
                      <strong>Codebase:</strong> BigInteger/pruning notes & module graph.
                    </li>
                  </ul>
                </div>
                <div className="p-4 rounded-lg bg-slate-50 border border-slate-200">
                  <h3 className="font-semibold text-sm text-slate-900 mb-1">
                    Future Roadmap
                  </h3>
                  <p className="text-xs text-slate-600 leading-relaxed">
                    Once the core research benchmarks are ready for publication, a 6th{' '}
                    <strong>Interactive Runner</strong> tab will allow visitors to configure
                    and run custom RPW experiments directly from the browser.
                  </p>
                </div>
              </div>
              <div className="pt-4 border-t border-slate-100 flex flex-wrap items-center justify-between gap-3 text-xs text-slate-500">
                <span>
                  Repository:{' '}
                  <a
                    href={`https://github.com/${GITHUB_OWNER}/${GITHUB_REPO}`}
                    target="_blank"
                    rel="noreferrer"
                    className="text-indigo-600 hover:underline font-medium"
                  >
                    github.com/{GITHUB_OWNER}/{GITHUB_REPO}
                  </a>
                </span>
                <span>Last synced: {repoData.generated_at}</span>
              </div>
            </div>
          </div>
        )}
      </main>

      {/* Floating Admin Save / Status Bar */}
      {(isAdmin || saveBanner) && (
        <div className="fixed bottom-4 inset-x-4 z-40 flex justify-center pointer-events-none">
          <div className="pointer-events-auto max-w-3xl w-full bg-slate-900 text-white rounded-xl shadow-2xl border border-slate-700 px-4 py-3 flex flex-wrap items-center justify-between gap-3">
            <div className="text-xs flex-1 min-w-[200px]">
              {saveBanner ? (
                <span
                  className={
                    saveBanner.type === 'error'
                      ? 'text-rose-300 font-medium'
                      : 'text-emerald-300 font-medium'
                  }
                >
                  {saveBanner.text}
                </span>
              ) : isDirty ? (
                <span className="text-amber-300 font-medium">
                  You have unsaved text edits. Publish to commit directly to{' '}
                  <code className="font-mono">main</code>.
                </span>
              ) : (
                <span className="text-slate-300">
                  Admin Edit Mode active — click any title, summary, or caption to edit.
                </span>
              )}
            </div>

            {isAdmin && (
              <div className="flex items-center gap-2 shrink-0">
                {isDirty && (
                  <button
                    onClick={handleDiscardChanges}
                    disabled={isSaving}
                    className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-medium text-slate-200 transition cursor-pointer disabled:opacity-50"
                  >
                    <RotateCcw className="w-3.5 h-3.5" />
                    Discard
                  </button>
                )}
                <button
                  onClick={handlePublishChanges}
                  disabled={!isDirty || isSaving}
                  className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg bg-indigo-500 hover:bg-indigo-400 text-xs font-semibold text-white transition cursor-pointer disabled:opacity-40"
                >
                  {isSaving ? (
                    <Loader2 className="w-3.5 h-3.5 animate-spin" />
                  ) : (
                    <Save className="w-3.5 h-3.5" />
                  )}
                  {isSaving ? 'Publishing...' : 'Save & Publish to GitHub'}
                </button>
              </div>
            )}
          </div>
        </div>
      )}
      <ImageLightbox image={lightboxImage} onClose={() => setLightboxImage(null)} />
    </div>
  );
}
