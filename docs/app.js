import {
  STAGES,
  LESSONS,
  GLOSSARY,
  LAB_HIGHLIGHTS,
  REPO_RAW,
  REPO_BLOB,
} from './data.js';

const STORAGE_KEY = 'cosmic_origins_state_v1';

const DEFAULT_PERSISTED = {
  completed: [],
  notes: {},
  activeStage: 1,
  activeLessonId: LESSONS[0]?.id || 's1-01',
  activeView: 'learn',
  filter: 'all',
  theme: 'dark',
  streakDays: 0,
  lastStudiedDate: null,
};

let persisted = loadState();

const ui = {
  mobileDetailOpen: false,
  playingVideoForId: null,
  glossaryQuery: '',
  labCycles: null,
  labSourceLabel: 'Telemetry Snapshot',
  labSyncTime: 'Tap Refresh for live GitHub feed',
  labFetchAttempted: false,
  confirmResetArmed: false,
  resetTimer: null,
  noteSaveTimer: null,
};

// ============================================================================
// Utilities & Safe Escaping
// ============================================================================

function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function formatInlineSafe(raw) {
  let s = escapeHtml(raw);
  // Render `code` safely
  s = s.replace(/`([^`]+)`/g, '<code>$1</code>');
  // Render **bold** safely
  s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  // Convert markdown links [label](https://...) safely
  s = s.replace(
    /\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
    '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>'
  );
  return s;
}

function todayIsoLocal() {
  const d = new Date();
  const y = d.getFullYear();
  const m = String(d.getMonth() + 1).padStart(2, '0');
  const day = String(d.getDate()).padStart(2, '0');
  return `${y}-${m}-${day}`;
}

function daysBetween(isoA, isoB) {
  if (!isoA || !isoB) return null;
  const a = new Date(`${isoA}T00:00:00Z`).getTime();
  const b = new Date(`${isoB}T00:00:00Z`).getTime();
  return Math.round((b - a) / 86400000);
}

function formatHoursMinutes(totalMin) {
  const hrs = Math.floor(totalMin / 60);
  const mins = Math.round(totalMin % 60);
  if (hrs === 0) return `${mins}m`;
  if (mins === 0) return `${hrs}h`;
  return `${hrs}h ${mins}m`;
}

function loadState() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return { ...DEFAULT_PERSISTED };
    const parsed = JSON.parse(raw);
    return {
      ...DEFAULT_PERSISTED,
      ...parsed,
      completed: Array.isArray(parsed.completed) ? parsed.completed : [],
      notes: parsed.notes && typeof parsed.notes === 'object' ? parsed.notes : {},
    };
  } catch {
    return { ...DEFAULT_PERSISTED };
  }
}

function saveState() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(persisted));
  } catch {
    // Ignore storage quota errors gracefully
  }
}

function isCompleted(id) {
  return persisted.completed.includes(id);
}

function showToast(message) {
  const region = document.getElementById('toast-region');
  if (!region) return;
  const el = document.createElement('div');
  el.className = 'toast';
  el.textContent = message;
  region.appendChild(el);
  setTimeout(() => {
    el.remove();
  }, 2600);
}

// ============================================================================
// Theme & Navigation
// ============================================================================

function applyTheme(theme) {
  const clean = theme === 'light' ? 'light' : 'dark';
  persisted.theme = clean;
  document.documentElement.setAttribute('data-theme', clean);
  const meta = document.getElementById('meta-theme-color');
  if (meta) {
    meta.setAttribute('content', clean === 'light' ? '#f6f4ef' : '#0e1116');
  }
}

function toggleTheme() {
  applyTheme(persisted.theme === 'dark' ? 'light' : 'dark');
  saveState();
  showToast(persisted.theme === 'light' ? 'Warm Archival Paper theme' : 'Observatory Dark theme');
}

function setView(viewName) {
  const valid = ['learn', 'lab', 'glossary', 'progress'];
  const target = valid.includes(viewName) ? viewName : 'learn';
  persisted.activeView = target;
  if (target !== 'learn') {
    ui.mobileDetailOpen = false;
  }
  saveState();

  document.querySelectorAll('.view-section').forEach((sec) => {
    const isMatch = sec.id === `view-${target}`;
    sec.hidden = !isMatch;
    sec.classList.toggle('is-active', isMatch);
  });

  document.querySelectorAll('[data-view]').forEach((btn) => {
    btn.classList.toggle('is-active', btn.getAttribute('data-view') === target);
  });

  updateMasthead(target);
  syncMobileDetailClasses();

  if (target === 'lab' && !ui.labFetchAttempted) {
    renderLab();
    fetchLiveLabLog();
  } else if (target === 'lab') {
    renderLab();
  } else if (target === 'glossary') {
    renderGlossary();
  } else if (target === 'progress') {
    renderProgressView();
  } else {
    renderLearnView();
  }
}

function updateMasthead(view) {
  const kicker = document.getElementById('masthead-kicker');
  const title = document.getElementById('masthead-title');
  const right = document.getElementById('masthead-right');
  if (!kicker || !title || !right) return;

  if (view === 'learn') {
    kicker.textContent = '6-STAGE VIDEO TRACK · HIGH-SCHOOL FRIENDLY';
    title.textContent = 'From High-School Physics to Existential Cosmology';
    right.hidden = false;
  } else if (view === 'lab') {
    kicker.textContent = 'LIVE GITHUB RESEARCH STREAM · RBROSSIII-LANG/COSMIC-ENGINE';
    title.textContent = 'Autonomous Cosmology & Black Hole Lab';
    right.hidden = false;
  } else if (view === 'glossary') {
    kicker.textContent = 'PLAIN-ENGLISH TRANSLATOR · ZERO PHD JARGON';
    title.textContent = 'Astrophysics & Cosmic Origins Glossary';
    right.hidden = true;
  } else {
    kicker.textContent = 'STUDY TELEMETRY & PORTABLE BACKUP';
    title.textContent = 'Your Cosmic Study Progress';
    right.hidden = false;
  }
}

function syncMobileDetailClasses() {
  const layout = document.getElementById('learn-layout');
  const isMobileDetail = persisted.activeView === 'learn' && ui.mobileDetailOpen;
  if (layout) {
    layout.classList.toggle('is-detail-open', isMobileDetail);
  }
  document.body.classList.toggle('is-mobile-detail', isMobileDetail);
}

function updateHeaderTelemetry() {
  const pillText = document.getElementById('header-progress-text');
  if (pillText) {
    pillText.textContent = `${persisted.completed.length} / ${LESSONS.length}`;
  }
  const resumeBtn = document.getElementById('btn-resume-next');
  if (resumeBtn) {
    const next = findNextIncompleteLesson();
    if (!next) {
      resumeBtn.textContent = 'Curriculum Complete ✓';
    } else if (persisted.completed.length === 0) {
      resumeBtn.textContent = 'Start Lesson 01 →';
    } else {
      resumeBtn.textContent = `Resume ${next.id.toUpperCase()} →`;
    }
  }
}

function findNextIncompleteLesson() {
  return LESSONS.find((l) => !isCompleted(l.id)) || null;
}

// ============================================================================
// Study State Mutations
// ============================================================================

function recordStudyActivity() {
  const today = todayIsoLocal();
  if (!persisted.lastStudiedDate) {
    persisted.streakDays = 1;
    persisted.lastStudiedDate = today;
  } else if (persisted.lastStudiedDate !== today) {
    const diff = daysBetween(persisted.lastStudiedDate, today);
    persisted.streakDays = diff === 1 ? (persisted.streakDays || 0) + 1 : 1;
    persisted.lastStudiedDate = today;
  }
}

function toggleLessonComplete(lessonId, silent = false) {
  const idx = persisted.completed.indexOf(lessonId);
  if (idx >= 0) {
    persisted.completed.splice(idx, 1);
    if (!silent) showToast('Marked as unwatched');
  } else {
    persisted.completed.push(lessonId);
    recordStudyActivity();
    if (!silent) showToast('Lesson completed ✓');
  }
  saveState();
  updateHeaderTelemetry();
  renderLearnView();
  if (persisted.activeView === 'progress') renderProgressView();
}

function markCompleteAndNext(lessonId) {
  if (!isCompleted(lessonId)) {
    persisted.completed.push(lessonId);
    recordStudyActivity();
  }
  const idx = LESSONS.findIndex((l) => l.id === lessonId);
  if (idx >= 0 && idx + 1 < LESSONS.length) {
    const nextLesson = LESSONS[idx + 1];
    persisted.activeStage = nextLesson.stage;
    persisted.activeLessonId = nextLesson.id;
    ui.playingVideoForId = null;
    showToast('Completed! Loading next lesson');
  } else {
    showToast('Final lesson completed — extraordinary milestone!');
  }
  saveState();
  updateHeaderTelemetry();
  renderLearnView();
  scrollDetailTop();
}

function selectLesson(lessonId, openMobileDetail = true) {
  const lesson = LESSONS.find((l) => l.id === lessonId);
  if (!lesson) return;
  persisted.activeStage = lesson.stage;
  persisted.activeLessonId = lesson.id;
  if (ui.playingVideoForId !== lesson.id) {
    ui.playingVideoForId = null;
  }
  if (openMobileDetail) {
    ui.mobileDetailOpen = true;
  }
  saveState();
  syncMobileDetailClasses();
  renderLearnView();
  if (openMobileDetail && window.innerWidth < 960) {
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }
}

function scrollDetailTop() {
  if (window.innerWidth < 960) {
    window.scrollTo({ top: 0, behavior: 'smooth' });
  } else {
    const detail = document.getElementById('learn-detail');
    detail?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }
}

// ============================================================================
// VIEW 1: LEARN RENDERING
// ============================================================================

function renderLearnView() {
  renderStagePills();
  renderStageSummary();
  renderFilterChips();
  renderLessonList();
  renderLessonDetail();
  syncMobileDetailClasses();
}

function renderStagePills() {
  const container = document.getElementById('stage-strip');
  if (!container) return;

  container.innerHTML = STAGES.map((stage) => {
    const stageLessons = LESSONS.filter((l) => l.stage === stage.id);
    const done = stageLessons.filter((l) => isCompleted(l.id)).length;
    const isActive = persisted.activeStage === stage.id;
    return `
      <button
        type="button"
        class="stage-pill ${isActive ? 'is-active' : ''}"
        data-stage-id="${stage.id}"
        role="tab"
        aria-selected="${isActive ? 'true' : 'false'}"
        id="stage-pill-${stage.id}"
      >
        <span class="stage-pill-code">STAGE 0${stage.id} · ${done}/${stageLessons.length}</span>
        <span class="stage-pill-meta">${escapeHtml(stage.shortLabel)}</span>
      </button>
    `;
  }).join('');

  container.querySelectorAll('.stage-pill').forEach((btn) => {
    btn.addEventListener('click', () => {
      const id = Number(btn.getAttribute('data-stage-id'));
      persisted.activeStage = id;
      const stageLessons = LESSONS.filter((l) => l.stage === id);
      if (stageLessons.length && !stageLessons.some((l) => l.id === persisted.activeLessonId)) {
        const firstIncomplete = stageLessons.find((l) => !isCompleted(l.id)) || stageLessons[0];
        persisted.activeLessonId = firstIncomplete.id;
        ui.playingVideoForId = null;
      }
      saveState();
      renderLearnView();
    });
  });
}

function renderStageSummary() {
  const card = document.getElementById('stage-summary-card');
  if (!card) return;
  const stage = STAGES.find((s) => s.id === persisted.activeStage) || STAGES[0];
  const stageLessons = LESSONS.filter((l) => l.stage === stage.id);
  const doneCount = stageLessons.filter((l) => isCompleted(l.id)).length;
  const totalMin = stageLessons.reduce((acc, l) => acc + (l.durationMin || 0), 0);
  const pct = stageLessons.length ? Math.round((doneCount / stageLessons.length) * 100) : 0;

  card.innerHTML = `
    <div class="stage-card-top">
      <span class="stage-card-eyebrow">Stage ${stage.id} of ${STAGES.length}</span>
      <span class="stage-card-pace">${escapeHtml(stage.pace)} · ${formatHoursMinutes(totalMin)}</span>
    </div>
    <h2 class="stage-card-title">${escapeHtml(stage.title)}</h2>
    <p class="stage-card-summary">${escapeHtml(stage.summary)}</p>
    <div class="stage-progress-track" aria-hidden="true">
      <div class="stage-progress-fill" style="width: ${pct}%"></div>
    </div>
    <div class="stage-progress-caption">${doneCount} of ${stageLessons.length} lessons completed (${pct}%)</div>
  `;
}

function renderFilterChips() {
  document.querySelectorAll('.filter-chip').forEach((btn) => {
    btn.classList.toggle('is-active', btn.getAttribute('data-filter') === persisted.filter);
  });
}

function renderLessonList() {
  const listEl = document.getElementById('lesson-list');
  if (!listEl) return;

  const stageLessons = LESSONS.filter((l) => l.stage === persisted.activeStage);
  const filtered = stageLessons.filter((l) => {
    if (persisted.filter === 'remaining') return !isCompleted(l.id);
    if (persisted.filter === 'completed') return isCompleted(l.id);
    if (persisted.filter === 'noted') return Boolean((persisted.notes[l.id] || '').trim());
    return true;
  });

  if (filtered.length === 0) {
    listEl.innerHTML = `
      <div class="empty-state">
        No lessons match this filter in Stage ${persisted.activeStage}. Try switching filter to <strong>All</strong>.
      </div>
    `;
    return;
  }

  listEl.innerHTML = filtered
    .map((l) => {
      const done = isCompleted(l.id);
      const selected = persisted.activeLessonId === l.id;
      const hasNote = Boolean((persisted.notes[l.id] || '').trim());
      const typeLabel = l.type === 'course' ? 'Series / Course' : 'Video';
      return `
        <div class="lesson-row ${done ? 'is-completed' : ''} ${selected ? 'is-selected' : ''}" role="listitem">
          <button
            type="button"
            class="lesson-check-btn"
            data-toggle-id="${escapeHtml(l.id)}"
            aria-label="${done ? 'Mark lesson unwatched' : 'Mark lesson completed'}: ${escapeHtml(l.title)}"
          >
            <span class="lesson-check-circle">
              ${done ? '<svg viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="20 6 9 17 4 12"></polyline></svg>' : ''}
            </span>
          </button>
          <button
            type="button"
            class="lesson-open-btn"
            data-open-id="${escapeHtml(l.id)}"
          >
            <div class="lesson-row-content">
              <div class="lesson-row-meta">
                <span class="lesson-num">#${escapeHtml(l.num)}</span>
                <span>${escapeHtml(l.duration)}</span>
                <span>·</span>
                <span>${typeLabel}</span>
                ${hasNote ? '<span class="lesson-note-dot" title="Has study notes"></span>' : ''}
              </div>
              <div class="lesson-row-title">${escapeHtml(l.title)}</div>
              <div class="lesson-row-creator">${escapeHtml(l.creator)}</div>
            </div>
            <svg class="lesson-row-chevron" viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
              <polyline points="9 18 15 12 9 6"></polyline>
            </svg>
          </button>
        </div>
      `;
    })
    .join('');

  listEl.querySelectorAll('[data-toggle-id]').forEach((btn) => {
    btn.addEventListener('click', (e) => {
      e.stopPropagation();
      toggleLessonComplete(btn.getAttribute('data-toggle-id'));
    });
  });

  listEl.querySelectorAll('[data-open-id]').forEach((btn) => {
    btn.addEventListener('click', () => {
      selectLesson(btn.getAttribute('data-open-id'), true);
    });
  });
}

function renderLessonDetail() {
  const container = document.getElementById('detail-body');
  const backMeta = document.getElementById('detail-backbar-meta');
  if (!container) return;

  const lesson =
    LESSONS.find((l) => l.id === persisted.activeLessonId) ||
    LESSONS.find((l) => l.stage === persisted.activeStage) ||
    LESSONS[0];

  if (!lesson) return;

  const stageLessons = LESSONS.filter((l) => l.stage === lesson.stage);
  const posInStage = stageLessons.findIndex((l) => l.id === lesson.id) + 1;
  const globalIdx = LESSONS.findIndex((l) => l.id === lesson.id);
  const prevLesson = globalIdx > 0 ? LESSONS[globalIdx - 1] : null;
  const nextLesson = globalIdx < LESSONS.length - 1 ? LESSONS[globalIdx + 1] : null;
  const done = isCompleted(lesson.id);
  const savedNote = persisted.notes[lesson.id] || '';
  const isPlaying = ui.playingVideoForId === lesson.id;

  if (backMeta) {
    backMeta.textContent = `Stage ${lesson.stage} · ${posInStage} / ${stageLessons.length}`;
  }

  let mediaBlock = '';
  if (lesson.type === 'youtube' && lesson.youtubeId) {
    const posterUrl = `https://i.ytimg.com/vi/${encodeURIComponent(lesson.youtubeId)}/hqdefault.jpg`;
    const watchUrl = `https://www.youtube.com/watch?v=${encodeURIComponent(lesson.youtubeId)}`;
    const embedUrl = `https://www.youtube-nocookie.com/embed/${encodeURIComponent(lesson.youtubeId)}?autoplay=1&rel=0&playsinline=1`;

    mediaBlock = `
      <div class="player-shell">
        <div class="player-aspect" id="player-aspect">
          ${
            isPlaying
              ? `<iframe src="${embedUrl}" title="${escapeHtml(lesson.title)}" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" allowfullscreen referrerpolicy="strict-origin-when-cross-origin"></iframe>`
              : `<button type="button" class="player-poster-btn" id="btn-play-poster" aria-label="Play video: ${escapeHtml(lesson.title)}">
                   <img class="player-poster-img" src="${posterUrl}" alt="${escapeHtml(lesson.title)} video thumbnail" loading="lazy">
                   <span class="player-poster-overlay">
                     <span class="player-play-circle">
                       <svg viewBox="0 0 24 24" width="26" height="26" fill="currentColor" aria-hidden="true"><polygon points="6 4 20 12 6 20 6 4"></polygon></svg>
                     </span>
                     <span class="player-poster-hint">Tap to Load Video · ${escapeHtml(lesson.duration)}</span>
                   </span>
                 </button>`
          }
        </div>
        <div class="player-subbar">
          <span>Embedded via privacy-enhanced YouTube player</span>
          <a href="${watchUrl}" target="_blank" rel="noopener noreferrer" class="btn-link-subtle">Open in YouTube App ↗</a>
        </div>
      </div>
    `;
  } else {
    mediaBlock = `
      <div class="course-launcher">
        <span class="course-badge">Free External Course / Lecture Series</span>
        <p class="course-launcher-copy">
          This lesson is a multi-episode university series hosted free online by <strong>${escapeHtml(lesson.creator)}</strong>. Open the site cleanly in a new tab, binge at your own pace (${escapeHtml(lesson.duration)}), and track your notes &amp; completion right here.
        </p>
        <div>
          <a href="${escapeHtml(lesson.externalUrl)}" target="_blank" rel="noopener noreferrer" class="btn-primary">
            Open Free Course Site ↗
          </a>
        </div>
      </div>
    `;
  }

  container.innerHTML = `
    ${mediaBlock}

    <div class="lesson-header-card">
      <div class="lesson-eyebrow">STAGE 0${lesson.stage} · EPISODE ${escapeHtml(lesson.num)} · ${escapeHtml(lesson.duration)}</div>
      <h2 class="lesson-title">${escapeHtml(lesson.title)}</h2>
      <div class="lesson-byline">Presented by <strong>${escapeHtml(lesson.creator)}</strong></div>
      <div class="lesson-actions-row">
        <button type="button" class="btn-primary" id="btn-complete-next">
          ${done ? (nextLesson ? 'Completed ✓ · Next Lesson →' : 'Curriculum Completed ✓') : nextLesson ? 'Mark Complete &amp; Next →' : 'Mark Final Lesson Complete ✓'}
        </button>
        <button type="button" class="${done ? 'btn-success-state' : 'btn-secondary'}" id="btn-toggle-complete">
          ${done ? 'Completed ✓ (Undo)' : 'Mark Complete'}
        </button>
      </div>
    </div>

    <div class="editorial-panels">
      <section class="editorial-panel">
        <div class="editorial-panel-label">Why This Matters</div>
        <p class="editorial-panel-text">${escapeHtml(lesson.whyItMatters)}</p>
      </section>

      <section class="editorial-panel">
        <div class="editorial-panel-label">Cosmic Engine Lab Connection</div>
        <p class="editorial-panel-text">${escapeHtml(lesson.labConnection)}</p>
        <div class="panel-link-row">
          <a href="${escapeHtml(lesson.labUrl)}" target="_blank" rel="noopener noreferrer" class="btn-link-subtle">Inspect Code / Lab Evidence on GitHub ↗</a>
        </div>
      </section>
    </div>

    <section class="tutor-card">
      <div class="tutor-card-header">
        <div class="editorial-panel-label" style="margin-bottom:0">AI Study Tutor Prompt (Ask Antigravity)</div>
        <button type="button" class="btn-secondary" id="btn-copy-prompt" style="min-height:38px;padding:0 13px;font-size:0.82rem;">Copy Study Prompt</button>
      </div>
      <blockquote class="tutor-quote">“${escapeHtml(lesson.tutorPrompt)}”</blockquote>
    </section>

    <section class="notes-card">
      <div class="notes-header">
        <label for="lesson-notes" class="editorial-panel-label" style="margin-bottom:0">Personal Field Notes</label>
        <span class="notes-status" id="notes-save-status">${savedNote.trim() ? 'Saved locally' : 'Auto-saves on this device'}</span>
      </div>
      <textarea
        id="lesson-notes"
        class="notes-textarea"
        placeholder="Jot down an aha moment, question for our AI tutor, or hypothesis for our next autonomous telescope run..."
      >${escapeHtml(savedNote)}</textarea>
    </section>

    <div class="detail-pager">
      <button type="button" class="btn-secondary" id="btn-prev-lesson" ${prevLesson ? '' : 'disabled style="opacity:0.45;cursor:not-allowed;"'}>
        ← Previous
      </button>
      <button type="button" class="btn-secondary" id="btn-next-lesson" ${nextLesson ? '' : 'disabled style="opacity:0.45;cursor:not-allowed;"'}>
        Next Lesson →
      </button>
    </div>
  `;

  // Bind poster click -> lazy YouTube iframe
  const posterBtn = document.getElementById('btn-play-poster');
  if (posterBtn && lesson.youtubeId) {
    posterBtn.addEventListener('click', () => {
      ui.playingVideoForId = lesson.id;
      const aspect = document.getElementById('player-aspect');
      if (aspect) {
        const embedUrl = `https://www.youtube-nocookie.com/embed/${encodeURIComponent(lesson.youtubeId)}?autoplay=1&rel=0&playsinline=1`;
        aspect.innerHTML = `<iframe src="${embedUrl}" title="${escapeHtml(lesson.title)}" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" allowfullscreen referrerpolicy="strict-origin-when-cross-origin"></iframe>`;
      }
    });
  }

  document.getElementById('btn-complete-next')?.addEventListener('click', () => {
    markCompleteAndNext(lesson.id);
  });

  document.getElementById('btn-toggle-complete')?.addEventListener('click', () => {
    toggleLessonComplete(lesson.id);
  });

  document.getElementById('btn-copy-prompt')?.addEventListener('click', () => {
    copyTextWithFallback(lesson.tutorPrompt);
  });

  const notesBox = document.getElementById('lesson-notes');
  const notesStatus = document.getElementById('notes-save-status');
  if (notesBox) {
    notesBox.addEventListener('input', () => {
      if (notesStatus) notesStatus.textContent = 'Saving...';
      clearTimeout(ui.noteSaveTimer);
      ui.noteSaveTimer = setTimeout(() => {
        const val = notesBox.value;
        if (val.trim()) {
          persisted.notes[lesson.id] = val;
        } else {
          delete persisted.notes[lesson.id];
        }
        saveState();
        if (notesStatus) notesStatus.textContent = 'Saved locally ✓';
        renderLessonList();
      }, 240);
    });
  }

  document.getElementById('btn-prev-lesson')?.addEventListener('click', () => {
    if (prevLesson) {
      selectLesson(prevLesson.id, true);
      scrollDetailTop();
    }
  });

  document.getElementById('btn-next-lesson')?.addEventListener('click', () => {
    if (nextLesson) {
      selectLesson(nextLesson.id, true);
      scrollDetailTop();
    }
  });
}

async function copyTextWithFallback(text) {
  try {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
      showToast('Study prompt copied ✓');
      return;
    }
  } catch {
    // Fall through to legacy textarea copy
  }
  const ta = document.createElement('textarea');
  ta.value = text;
  ta.setAttribute('readonly', '');
  ta.style.position = 'fixed';
  ta.style.opacity = '0';
  document.body.appendChild(ta);
  ta.select();
  try {
    document.execCommand('copy');
    showToast('Study prompt copied ✓');
  } catch {
    showToast('Unable to copy automatically — select text above');
  } finally {
    ta.remove();
  }
}

// ============================================================================
// VIEW 2: LAB LIVE
// ============================================================================

async function fetchLiveLabLog() {
  ui.labFetchAttempted = true;
  const badge = document.getElementById('lab-source-badge');
  const syncEl = document.getElementById('lab-sync-time');
  if (syncEl) syncEl.textContent = 'Syncing with GitHub...';

  try {
    const res = await fetch(`${REPO_RAW}/LAB_LOG.md`, { cache: 'no-store' });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const markdown = await res.text();
    const parsed = parseLabLogMarkdown(markdown);
    if (parsed.length > 0) {
      ui.labCycles = parsed;
      ui.labSourceLabel = 'Live GitHub Feed';
      ui.labSyncTime = `Synced ${new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}`;
    } else {
      ui.labCycles = LAB_HIGHLIGHTS.fallbackCycles;
      ui.labSourceLabel = 'Cached Snapshot';
      ui.labSyncTime = 'Fallback snapshot loaded';
    }
  } catch {
    ui.labCycles = LAB_HIGHLIGHTS.fallbackCycles;
    ui.labSourceLabel = 'Offline / Snapshot Mode';
    ui.labSyncTime = 'Live sync unavailable offline';
  }

  if (badge) badge.textContent = ui.labSourceLabel;
  if (syncEl) syncEl.textContent = ui.labSyncTime;
  renderLabFeed();
}

function parseLabLogMarkdown(md) {
  const lines = md.split(/\r?\n/);
  const sections = [];
  let current = null;

  for (const line of lines) {
    const headingMatch = line.match(/^##+\s+(.+)/);
    if (headingMatch) {
      if (current && current.bullets.length > 0) sections.push(current);
      current = { title: headingMatch[1].trim(), bullets: [] };
      continue;
    }
    const bulletMatch = line.match(/^\s*[-*]\s+(.+)/);
    if (bulletMatch && current) {
      current.bullets.push(bulletMatch[1].trim());
    }
  }
  if (current && current.bullets.length > 0) sections.push(current);

  // Show newest cycles first (limit to top 8 readable sections)
  return sections.reverse().slice(0, 8);
}

function renderLab() {
  const badge = document.getElementById('lab-source-badge');
  const syncEl = document.getElementById('lab-sync-time');
  const headlineEl = document.getElementById('lab-headline-card');
  const metricsEl = document.getElementById('lab-metrics-grid');
  const plotsEl = document.getElementById('lab-plots-grid');

  if (badge) badge.textContent = ui.labSourceLabel;
  if (syncEl) syncEl.textContent = ui.labSyncTime;
  if (headlineEl) headlineEl.innerHTML = formatInlineSafe(LAB_HIGHLIGHTS.headline);

  if (metricsEl) {
    metricsEl.innerHTML = LAB_HIGHLIGHTS.metrics
      .map(
        (m) => `
        <div class="metric-card">
          <div class="metric-label">${escapeHtml(m.label)}</div>
          <div class="metric-value">${escapeHtml(m.value)}</div>
          <div class="metric-sub">${escapeHtml(m.sub)}</div>
        </div>
      `
      )
      .join('');
  }

  if (plotsEl) {
    plotsEl.innerHTML = LAB_HIGHLIGHTS.plots
      .map(
        (p, idx) => `
        <button type="button" class="plot-card" data-plot-idx="${idx}">
          <div class="plot-thumb-wrap">
            <img class="plot-thumb-img" src="${escapeHtml(p.src)}" alt="${escapeHtml(p.title)}" loading="lazy">
          </div>
          <div class="plot-card-body">
            <div class="plot-cycle">${escapeHtml(p.cycle)}</div>
            <div class="plot-title">${escapeHtml(p.title)}</div>
            <div class="plot-caption">${escapeHtml(p.caption)}</div>
          </div>
        </button>
      `
      )
      .join('');

    plotsEl.querySelectorAll('[data-plot-idx]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const plot = LAB_HIGHLIGHTS.plots[Number(btn.getAttribute('data-plot-idx'))];
        if (plot) openPlotLightbox(plot);
      });
    });
  }

  renderLabFeed();
}

function renderLabFeed() {
  const feedEl = document.getElementById('lab-feed-list');
  if (!feedEl) return;
  const cycles = ui.labCycles || LAB_HIGHLIGHTS.fallbackCycles;

  feedEl.innerHTML = cycles
    .map(
      (c) => `
      <article class="lab-cycle-card">
        <h3 class="lab-cycle-title">${formatInlineSafe(c.title)}</h3>
        <ul class="lab-cycle-bullets">
          ${c.bullets.slice(0, 6).map((b) => `<li>${formatInlineSafe(b)}</li>`).join('')}
        </ul>
      </article>
    `
    )
    .join('');
}

function openPlotLightbox(plot) {
  const modal = document.getElementById('plot-lightbox');
  if (!modal) return;
  document.getElementById('lightbox-cycle').textContent = plot.cycle;
  document.getElementById('lightbox-title').textContent = plot.title;
  const img = document.getElementById('lightbox-img');
  img.src = plot.src;
  img.alt = plot.title;
  document.getElementById('lightbox-caption').textContent = plot.caption;
  modal.hidden = false;
}

// ============================================================================
// VIEW 3: GLOSSARY
// ============================================================================

function renderGlossary() {
  const grid = document.getElementById('glossary-grid');
  const countEl = document.getElementById('glossary-count');
  const clearBtn = document.getElementById('btn-glossary-clear');
  if (!grid) return;

  const q = ui.glossaryQuery.trim().toLowerCase();
  if (clearBtn) clearBtn.hidden = !q;

  const matches = GLOSSARY.filter((item) => {
    if (!q) return true;
    return (
      item.term.toLowerCase().includes(q) ||
      item.analogy.toLowerCase().includes(q) ||
      item.detail.toLowerCase().includes(q)
    );
  });

  if (countEl) {
    countEl.textContent = `${matches.length} of ${GLOSSARY.length} concepts`;
  }

  if (matches.length === 0) {
    grid.innerHTML = `<div class="empty-state">No concepts matched “${escapeHtml(ui.glossaryQuery)}”.</div>`;
    return;
  }

  grid.innerHTML = matches
    .map(
      (g) => `
      <article class="glossary-card">
        <h3 class="glossary-term">${escapeHtml(g.term)}</h3>
        <p class="glossary-analogy">${escapeHtml(g.analogy)}</p>
        <p class="glossary-detail">${escapeHtml(g.detail)}</p>
      </article>
    `
    )
    .join('');
}

// ============================================================================
// VIEW 4: PROGRESS & BACKUP
// ============================================================================

function renderProgressView() {
  const shell = document.getElementById('progress-shell');
  if (!shell) return;

  const totalCount = LESSONS.length;
  const doneCount = persisted.completed.length;
  const pct = totalCount ? Math.round((doneCount / totalCount) * 100) : 0;
  const doneMin = LESSONS.filter((l) => isCompleted(l.id)).reduce((s, l) => s + (l.durationMin || 0), 0);
  const totalMin = LESSONS.reduce((s, l) => s + (l.durationMin || 0), 0);
  const noteEntries = Object.entries(persisted.notes).filter(([, val]) => val && val.trim());

  const radius = 46;
  const circumference = 2 * Math.PI * radius;
  const offset = circumference - (pct / 100) * circumference;

  const stageCardsHtml = STAGES.map((stage) => {
    const items = LESSONS.filter((l) => l.stage === stage.id);
    const sDone = items.filter((l) => isCompleted(l.id)).length;
    const sPct = items.length ? Math.round((sDone / items.length) * 100) : 0;
    return `
      <div class="stage-matrix-card">
        <div class="stage-matrix-top">
          <div class="stage-matrix-title">Stage 0${stage.id}: ${escapeHtml(stage.shortLabel)}</div>
          <div class="stage-matrix-count">${sDone}/${items.length}</div>
        </div>
        <div class="stage-progress-track">
          <div class="stage-progress-fill" style="width:${sPct}%"></div>
        </div>
        <div>
          <button type="button" class="btn-link-subtle" data-jump-stage="${stage.id}">Open Stage ${stage.id} →</button>
        </div>
      </div>
    `;
  }).join('');

  const notesHtml = noteEntries.length
    ? noteEntries
        .map(([lessonId, text]) => {
          const lesson = LESSONS.find((l) => l.id === lessonId);
          return `
            <div class="note-digest-item">
              <div class="note-digest-head">
                <strong>${escapeHtml(lesson ? `#${lesson.num} · ${lesson.title}` : lessonId)}</strong>
                <button type="button" class="btn-link-subtle" data-jump-lesson="${escapeHtml(lessonId)}">Open →</button>
              </div>
              <p class="note-digest-text">${escapeHtml(text)}</p>
            </div>
          `;
        })
        .join('')
    : `<p class="modal-desc" style="margin-top:8px;">No field notes written yet. Open any lesson and jot down an insight or question below the player.</p>`;

  shell.innerHTML = `
    <div class="progress-hero">
      <div class="ring-wrap" aria-label="${pct}% curriculum complete">
        <svg class="ring-svg" width="112" height="112" viewBox="0 0 112 112">
          <circle class="ring-track" cx="56" cy="56" r="${radius}" fill="none" stroke-width="8"></circle>
          <circle
            class="ring-value"
            cx="56"
            cy="56"
            r="${radius}"
            fill="none"
            stroke-width="8"
            stroke-linecap="round"
            stroke-dasharray="${circumference.toFixed(1)}"
            stroke-dashoffset="${offset.toFixed(1)}"
          ></circle>
        </svg>
        <div class="ring-center">
          <span class="ring-pct">${pct}%</span>
          <span class="ring-label">complete</span>
        </div>
      </div>

      <div class="progress-hero-stats">
        <div class="stat-mini">
          <div class="stat-mini-val">${doneCount} / ${totalCount}</div>
          <div class="stat-mini-lbl">Lessons Watched</div>
        </div>
        <div class="stat-mini">
          <div class="stat-mini-val">${formatHoursMinutes(doneMin)}</div>
          <div class="stat-mini-lbl">Time Studied (of ${formatHoursMinutes(totalMin)})</div>
        </div>
        <div class="stat-mini">
          <div class="stat-mini-val">${persisted.streakDays || 0} day${persisted.streakDays === 1 ? '' : 's'}</div>
          <div class="stat-mini-lbl">Study Streak</div>
        </div>
        <div class="stat-mini">
          <div class="stat-mini-val">${noteEntries.length}</div>
          <div class="stat-mini-lbl">Annotated Notes</div>
        </div>
      </div>
    </div>

    <div class="section-header-row">
      <h2 class="section-heading">Stage Breakdown</h2>
    </div>
    <div class="stage-matrix">${stageCardsHtml}</div>

    <div class="notes-digest-card">
      <h2 class="section-heading">Your Field Notes Digest</h2>
      <div class="notes-digest-list">${notesHtml}</div>
    </div>

    <div class="backup-card">
      <h2 class="section-heading">Sync &amp; Portable Backup</h2>
      <p class="modal-desc" style="margin-top:6px;">
        Your progress and notes live privately in this device’s storage. Export a tiny JSON file anytime to back up or transfer progress between your iPhone and iPad.
      </p>
      <div class="backup-actions">
        <button type="button" class="btn-primary" id="btn-export-json">Export Backup (.json)</button>
        <button type="button" class="btn-secondary" id="btn-open-import">Import Backup</button>
        <button type="button" class="btn-danger-outline" id="btn-reset-progress">
          ${ui.confirmResetArmed ? 'Tap Again to Confirm Reset' : 'Reset All Progress'}
        </button>
      </div>
    </div>

    <div class="install-card">
      <h2 class="section-heading">Install on iPhone or iPad Home Screen</h2>
      <ol class="install-steps">
        <li>Open this URL in <strong>Safari</strong> on your iPhone or iPad.</li>
        <li>Tap the <strong>Share</strong> icon (square with upward arrow).</li>
        <li>Tap <strong>Add to Home Screen</strong> — Cosmic Origins launches full-screen just like a native app.</li>
      </ol>
    </div>
  `;

  shell.querySelectorAll('[data-jump-stage]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const stageId = Number(btn.getAttribute('data-jump-stage'));
      persisted.activeStage = stageId;
      const first = LESSONS.find((l) => l.stage === stageId && !isCompleted(l.id)) || LESSONS.find((l) => l.stage === stageId);
      if (first) persisted.activeLessonId = first.id;
      ui.mobileDetailOpen = false;
      saveState();
      setView('learn');
    });
  });

  shell.querySelectorAll('[data-jump-lesson]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const id = btn.getAttribute('data-jump-lesson');
      setView('learn');
      selectLesson(id, true);
    });
  });

  document.getElementById('btn-export-json')?.addEventListener('click', exportBackupJson);
  document.getElementById('btn-open-import')?.addEventListener('click', () => {
    document.getElementById('import-modal').hidden = false;
  });

  document.getElementById('btn-reset-progress')?.addEventListener('click', () => {
    if (!ui.confirmResetArmed) {
      ui.confirmResetArmed = true;
      renderProgressView();
      clearTimeout(ui.resetTimer);
      ui.resetTimer = setTimeout(() => {
        ui.confirmResetArmed = false;
        if (persisted.activeView === 'progress') renderProgressView();
      }, 5000);
    } else {
      ui.confirmResetArmed = false;
      clearTimeout(ui.resetTimer);
      persisted.completed = [];
      persisted.notes = {};
      persisted.streakDays = 0;
      persisted.lastStudiedDate = null;
      saveState();
      updateHeaderTelemetry();
      renderProgressView();
      showToast('All study progress cleared');
    }
  });
}

function exportBackupJson() {
  const payload = JSON.stringify(persisted, null, 2);
  const blob = new Blob([payload], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `cosmic-origins-backup-${todayIsoLocal()}.json`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
  showToast('Study backup exported ✓');
}

function applyImportedJson(rawText) {
  try {
    const parsed = JSON.parse(rawText);
    if (!parsed || typeof parsed !== 'object') throw new Error('Invalid JSON');
    const validIds = new Set(LESSONS.map((l) => l.id));
    const completed = Array.isArray(parsed.completed)
      ? parsed.completed.filter((id) => typeof id === 'string' && validIds.has(id))
      : [];
    const notes = {};
    if (parsed.notes && typeof parsed.notes === 'object') {
      for (const [k, v] of Object.entries(parsed.notes)) {
        if (validIds.has(k) && typeof v === 'string' && v.trim()) {
          notes[k] = v;
        }
      }
    }
    persisted = {
      ...persisted,
      completed,
      notes,
      streakDays: Number.isFinite(parsed.streakDays) ? parsed.streakDays : persisted.streakDays,
      lastStudiedDate: typeof parsed.lastStudiedDate === 'string' ? parsed.lastStudiedDate : persisted.lastStudiedDate,
      theme: parsed.theme === 'light' ? 'light' : 'dark',
    };
    applyTheme(persisted.theme);
    saveState();
    updateHeaderTelemetry();
    document.getElementById('import-modal').hidden = true;
    renderProgressView();
    showToast(`Restored ${completed.length} completed lessons ✓`);
  } catch {
    showToast('Could not parse backup JSON');
  }
}

// ============================================================================
// Event Wiring & Bootstrap
// ============================================================================

function init() {
  applyTheme(persisted.theme);
  updateHeaderTelemetry();

  // Brand click -> return to curriculum
  document.getElementById('brand-home')?.addEventListener('click', (e) => {
    e.preventDefault();
    ui.mobileDetailOpen = false;
    setView('learn');
  });

  // View navigation tabs (header + bottom bar)
  document.querySelectorAll('[data-view]').forEach((btn) => {
    btn.addEventListener('click', () => {
      setView(btn.getAttribute('data-view'));
    });
  });

  // Header progress pill -> Progress view
  document.getElementById('header-progress-pill')?.addEventListener('click', () => {
    setView('progress');
  });

  // Theme toggle
  document.getElementById('btn-theme')?.addEventListener('click', toggleTheme);

  // Resume Next button
  document.getElementById('btn-resume-next')?.addEventListener('click', () => {
    const target = findNextIncompleteLesson() || LESSONS[0];
    setView('learn');
    selectLesson(target.id, true);
  });

  // Filter chips
  document.querySelectorAll('.filter-chip').forEach((btn) => {
    btn.addEventListener('click', () => {
      persisted.filter = btn.getAttribute('data-filter') || 'all';
      saveState();
      renderFilterChips();
      renderLessonList();
    });
  });

  // Mobile Back button
  document.getElementById('btn-back-to-list')?.addEventListener('click', () => {
    ui.mobileDetailOpen = false;
    syncMobileDetailClasses();
  });

  // Refresh Lab Live
  document.getElementById('btn-refresh-lab')?.addEventListener('click', fetchLiveLabLog);

  // Glossary Search
  const searchInput = document.getElementById('glossary-search');
  if (searchInput) {
    searchInput.addEventListener('input', () => {
      ui.glossaryQuery = searchInput.value;
      renderGlossary();
    });
  }
  document.getElementById('btn-glossary-clear')?.addEventListener('click', () => {
    ui.glossaryQuery = '';
    if (searchInput) {
      searchInput.value = '';
      searchInput.focus();
    }
    renderGlossary();
  });

  // Plot Lightbox Close
  const lightbox = document.getElementById('plot-lightbox');
  document.getElementById('btn-close-lightbox')?.addEventListener('click', () => {
    if (lightbox) lightbox.hidden = true;
  });
  lightbox?.addEventListener('click', (e) => {
    if (e.target === lightbox) lightbox.hidden = true;
  });

  // Import Modal Wiring
  const importModal = document.getElementById('import-modal');
  const closeImport = () => {
    if (importModal) importModal.hidden = true;
  };
  document.getElementById('btn-close-import')?.addEventListener('click', closeImport);
  document.getElementById('btn-cancel-import')?.addEventListener('click', closeImport);
  importModal?.addEventListener('click', (e) => {
    if (e.target === importModal) closeImport();
  });

  document.getElementById('import-file-input')?.addEventListener('change', async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const text = await file.text();
    const ta = document.getElementById('import-json-text');
    if (ta) ta.value = text;
  });

  document.getElementById('btn-confirm-import')?.addEventListener('click', () => {
    const raw = document.getElementById('import-json-text')?.value || '';
    applyImportedJson(raw);
  });

  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      if (lightbox && !lightbox.hidden) lightbox.hidden = true;
      if (importModal && !importModal.hidden) importModal.hidden = true;
    }
  });

  // Initial View Render
  setView(persisted.activeView || 'learn');

  // Register Offline Service Worker
  if ('serviceWorker' in navigator) {
    window.addEventListener('load', () => {
      navigator.serviceWorker.register('./sw.js').catch(() => {
        // Silent fail if blocked or unsupported
      });
    });
  }
}

init();
