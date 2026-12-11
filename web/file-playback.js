"use strict";

// Each reply covers a short interval of an existing local file. Only a row
// matching the picture on screen may draw a box.
function recordingPlayback() {
  let run;
  const startupMilliseconds = 1200;
  const startupCoverage = .85;
  const maximumLeadSeconds = 4.9;
  function reset() {
    const previous = run;
    run = null;
    if (!previous) return;
    previous.abort.abort();
    previous.prime?.finish();
    if (!previous.requested || !token) return;
    fetch("/api/file-window",{method:"POST",keepalive:true,
      headers:{"Content-Type":"application/json","X-Review-Token":token},
      body:JSON.stringify({session:previous.key,action:"close"})}).catch(()=>{});
  }
  async function fill(s,start,index) {
    s.pending = true;
    const requested = performance.now();
    let received = false;
    try {
      if (!token) await connectDetector();
      if (s !== run) return;
      const remaining = s.prime ? Math.max(0,s.prime.deadline-performance.now()) / 1000 : 0;
      const ahead = Math.max(0,Math.min(Math.floor(5*s.fps),start-index+Math.round(remaining*s.fps)));
      const focusedFrame = s.stillFrame ?? (!s.requested && index > 0 ? index : null);
      const focus = focusedFrame !== null && start <= focusedFrame && focusedFrame < start+Math.round(s.fps)
        ? focusedFrame : undefined;
      const request = () => fetch("/api/file-window",{method:"POST",signal:s.abort.signal,
        headers:{"Content-Type":"application/json","X-Review-Token":token},
        body:JSON.stringify({clip:s.clip,session:s.key,frame:start,ahead,focus})});
      s.requested = true;
      let response = await request();
      if (response.status === 403 && s === run) {
        await connectDetector(true);
        if (s !== run) return;
        response = await request();
      }
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || "File detection unavailable.");
      if (s !== run) return;
      const observed = (performance.now()-requested) / 1000;
      const playhead = Math.max(s.lastFrame,Math.floor(video.currentTime*s.fps));
      s.turnaround = s.turnaround ? .75*s.turnaround+.25*observed : observed;
      s.lateWindows = result.next <= playhead+Math.round(s.fps*.25) ? s.lateWindows+1 : 0;
      s.next = result.next;
      s.total = result.total;
      for (let i=0;i<result.rows.length;i++) {
        const frame = result.start+i;
        if (frame > s.lastFrame && frame >= s.firstFrame) s.frames.set(frame,result.rows[i][1]);
      }
      if (s.stillFrame !== null && video.paused && !video.seeking && !document.hidden &&
          Math.round(video.currentTime*s.fps) === s.stillFrame && s.frames.has(s.stillFrame)) {
        draw(s.frames.get(s.stillFrame),video.currentTime);
      }
      if (s.prime && s.next >= s.prime.through && s.frames.has(s.firstFrame)) s.prime.finish();
      received = true;
    } catch (cause) {
      if (s === run) detectionError(cause.message);
    } finally {
      s.pending = false;
      if (received && s === run && !video.seeking && !video.ended && !document.hidden &&
          (s.prime || s.stillFrame !== null || !video.paused))
        pump(s,Math.max(s.lastFrame,Math.floor(video.currentTime*s.fps)));
    }
  }
  function windowAt(index, span) {
    const midpoint = Math.floor(span/2);
    return index < midpoint ? 0 : index-(index-midpoint)%span;
  }
  function pump(s,index) {
    if (s.pending || s.next >= s.total || s.next >= index + maximumLeadSeconds*s.fps) return;
    if (s.stillFrame !== null && s.next > s.stillFrame) return;
    const span = Math.round(s.fps);
    let start = s.next;
    if (!s.prime && s.stillFrame === null && s.turnaround) {
      const nextEnd = start + (start ? span : Math.floor(span/2));
      const responseAt = index + Math.round(Math.min(3.2,s.turnaround)*video.playbackRate*s.fps);
      // Keep tracking continuous while a useful part of the window can still
      // be shown. An occasional slow frame must not reset the tracker twice.
      if (nextEnd <= index || s.lateWindows >= 2 && nextEnd <= responseAt) {
        const target = Math.ceil((responseAt+s.fps*.15)/span)*span;
        start = Math.max(start,windowAt(Math.min(s.total-1,target),span));
      }
    }
    fill(s,start,index);
  }
  function source(seconds, includePreviousWindow = false) {
    const card = document.querySelector('[data-clip][aria-pressed="true"]');
    if (!card || !Number.isFinite(seconds)) return null;
    const fps = Number(card.dataset.fps), total = Number(card.dataset.frames);
    if (!Number.isFinite(fps) || fps <= 0 || !Number.isInteger(total) || total < 1) return null;
    const index = Math.max(0,Math.min(total-1,Math.round(seconds*fps)));
    const span = Math.round(fps);
    const start = windowAt(Math.max(0,index-(includePreviousWindow ? span : 0)),span);
    if (run && run.clip !== card.dataset.clip) reset();
    if (!run) run = {key:crypto.randomUUID(),abort:new AbortController(),clip:card.dataset.clip,
      next:start,pending:false,requested:false,total,fps,turnaround:0,lateWindows:0,
      firstFrame:index,lastFrame:-1,frames:new Map(),primed:false,prime:null,stillFrame:null};
    return {s:run,index};
  }
  function prepare() {
    const selected = source(video.currentTime);
    if (!selected || document.hidden) return;
    const {s,index} = selected;
    s.primed = true;
    return new Promise(resolve => {
      function finish() {
        clearTimeout(timer);
        s.prime = null;
        resolve();
      }
      const timer = setTimeout(finish,startupMilliseconds);
      const through = Math.min(s.total,index+Math.ceil(startupCoverage*s.fps*video.playbackRate));
      s.prime = {deadline:performance.now()+startupMilliseconds,through,finish};
      pump(s,index);
    });
  }
  function consumePreparation() {
    if (!run?.primed) return false;
    run.primed = false;
    run.prime?.finish();
    return true;
  }
  function start() {
    if (video.paused || video.ended || video.seeking || document.hidden) return;
    const selected = source(video.currentTime);
    if (selected) pump(selected.s,selected.index);
  }
  function inspectStillFrame() {
    if (!video.paused || video.ended || video.seeking || video.readyState < 1 || document.hidden) return;
    // Let the same tracker see the previous window when a single frame is ambiguous.
    const selected = source(video.currentTime, true);
    if (!selected) return;
    const {s,index} = selected;
    s.stillFrame = index;
    if (s.frames.has(index)) draw(s.frames.get(index),video.currentTime);
    else pump(s,index);
  }
  function present(seconds) {
    const selected = source(seconds);
    if (!selected) return;
    const {s,index} = selected;
    if (s.lastFrame === index) return;
    s.lastFrame = index;
    // پردازش در پس‌زمینه جلو می‌رود. برای این فریم فقط نتیجهٔ همان فریم را می‌کشیم.
    // اگر جوابش نرسیده باشد، تصویر بدون کادر پخش می‌شود.
    pump(s,index);
    draw(s.frames.get(index) || [],seconds);
    for (const frame of s.frames.keys()) {
      if (frame > index) break;
      s.frames.delete(frame);
    }
  }
  return {present,reset,start,prepare,consumePreparation,inspectStillFrame};
}
